package nn

import (
	"encoding/binary"
	"math"

	"github.com/ollama/ollama/x/mlxrunner/batch"
	"github.com/ollama/ollama/x/mlxrunner/mlx"
)

// AttentionMask describes an attention mask in four states:
//   - zero value: no mask.
//   - flag-form causal (causal=true only): dispatches to the MLX
//     kernel's mask_mode="causal" fast path.
//   - additive tensor (array!=nil): broadcast-compatible with
//     [B, 1, L, K]; contributed by QPaddingMask, KPaddingMask, or
//     cache appliers and accumulated via Add.
//   - causal with relaxation rectangles: materialized by AsArray.
//
// The mask is a pure logical description — it carries no batch.
// Materialization (AsArray) takes the per-forward *batch.Batch as
// an argument, and SDPA takes the batch as its first parameter.
//
// All fields are comparable, so AttentionMask values compare with ==
// by full identity — SDPA uses this directly as a dispatch-cache key.
type AttentionMask struct {
	causal      bool
	relaxations *relaxNode
	array       *mlx.Array
}

type relaxRect struct {
	row, qLo, qHi, kLo, kHi int
}

// relaxNode is a singly-linked list node holding relaxation
// rectangles. Order is irrelevant — AsArray composes them as a
// union. A pointer-linked list (rather than a slice) keeps
// AttentionMask comparable.
type relaxNode struct {
	rect relaxRect
	next *relaxNode
}

// CausalMask returns a flag-form causal mask. The mask stays
// tensor-free — hitting the kernel's mask_mode="causal" fast path —
// until something composes a relaxation, padding, or applier tensor
// onto it; then SDPA materializes via AsArray.
func CausalMask() AttentionMask {
	return AttentionMask{causal: true}
}

// ArrayMask wraps an explicit additive tensor broadcast-compatible
// with [B, 1, L, K].
func ArrayMask(a *mlx.Array) AttentionMask {
	return AttentionMask{array: a}
}

// Relax records a relaxation rectangle for batch row — positions
// (q, k) with q in [qLo, qHi) and k in [kLo, kHi) become freely
// attendable regardless of the causal base. Coordinates are absolute
// sequence positions on both axes, matching how causal is defined
// (k <= q). Multiple calls compose as a union per row.
//
// Rectangles that cannot change any cell — empty or already fully
// inside causal (kHi-1 <= qLo) — are dropped so IsCausal stays true
// and the mask remains on the kernel's fast path.
//
// Panics on pure ArrayMask (the caller owns the tensor and should
// modify it directly) or on the zero mask (nothing to relax).
func (m AttentionMask) Relax(row, qLo, qHi, kLo, kHi int) AttentionMask {
	if !m.causal {
		if m.array != nil {
			panic("AttentionMask.Relax: cannot relax a pure ArrayMask; modify the tensor directly")
		}
		panic("AttentionMask.Relax: cannot relax a zero mask")
	}
	if qLo >= qHi || kLo >= kHi {
		return m
	}
	if kHi-1 <= qLo {
		return m
	}
	m.relaxations = &relaxNode{
		rect: relaxRect{row: row, qLo: qLo, qHi: qHi, kLo: kLo, kHi: kHi},
		next: m.relaxations,
	}
	return m
}

// Add returns the element-wise sum of this mask and other. Masks are
// additive and apply before softmax, so this is intersection
// semantics — a position is valid only if both sides have 0 there.
//
// Relaxations do not win under Add: a causal-with-Relax mask plus a
// plain causal mask yields plain causal, because the plain causal
// side re-blocks the relaxed above-diagonal positions with -inf.
func (m AttentionMask) Add(other AttentionMask) AttentionMask {
	if m.IsZero() {
		return other
	}
	if other.IsZero() {
		return m
	}
	result := AttentionMask{
		causal: m.causal || other.causal,
	}
	switch {
	case m.relaxations != nil && other.relaxations != nil:
		// Prepend m's rects onto other's head; list order is
		// irrelevant since AsArray composes them as a union.
		list := other.relaxations
		for n := m.relaxations; n != nil; n = n.next {
			list = &relaxNode{rect: n.rect, next: list}
		}
		result.relaxations = list
	case m.relaxations != nil:
		result.relaxations = m.relaxations
	case other.relaxations != nil:
		result.relaxations = other.relaxations
	}
	switch {
	case m.array != nil && other.array != nil:
		result.array = mlx.Add(m.array, other.array)
	case m.array != nil:
		result.array = m.array
	case other.array != nil:
		result.array = other.array
	}
	return result
}

// AsArray materializes the mask as a [B, 1, L, K] additive tensor
// (0 where valid, -inf where blocked). B and L come from b; K and
// dtype come from the caller. Column k corresponds to absolute
// position pStart+k, where pStart = max(0, off+L-K) per row —
// matching the layout of a cache whose storage holds the last K
// positions ending at off+L-1.
//
// Composition order:
//  1. Start from zero.
//  2. If m.causal: -inf where pStart+k > SeqOffsets[b] + q per row.
//  3. Apply m.relaxations (qLo/qHi and kLo/kHi are absolute positions).
//  4. Add m.array if present.
//
// Returns nil for the zero mask. For a pure ArrayMask, returns
// m.array unchanged (b is ignored).
func (m AttentionMask) AsArray(b *batch.Batch, K int, dtype mlx.DType) *mlx.Array {
	if m.IsZero() {
		return nil
	}

	// Pure ArrayMask: caller owns the tensor, nothing to compose.
	if !m.causal && m.relaxations == nil && m.array != nil {
		return m.array
	}

	B := len(b.SeqOffsets)
	L := b.InputIDs.Dim(1)

	negInf := float32(math.Inf(-1))
	vals := make([]float32, B*L*K)
	if m.causal {
		for bi := range B {
			off := int(b.SeqOffsets[bi])
			pStart := max(0, off+L-K)
			base := bi * L * K
			for q := range L {
				absQ := off + q
				row := base + q*K
				for k := range K {
					if pStart+k > absQ {
						vals[row+k] = negInf
					}
				}
			}
		}
	}

	for n := m.relaxations; n != nil; n = n.next {
		r := n.rect
		if r.row < 0 || r.row >= B {
			continue
		}
		off := int(b.SeqOffsets[r.row])
		pStart := max(0, off+L-K)
		qLo := clamp(r.qLo-off, 0, L)
		qHi := clamp(r.qHi-off, 0, L)
		kLo := clamp(r.kLo-pStart, 0, K)
		kHi := clamp(r.kHi-pStart, 0, K)
		base := r.row * L * K
		for q := qLo; q < qHi; q++ {
			row := base + q*K
			for k := kLo; k < kHi; k++ {
				vals[row+k] = 0
			}
		}
	}

	out := mlx.FromValues(vals, B, 1, L, K)
	if m.array != nil {
		out = mlx.Add(out, m.array)
	}
	if dtype != mlx.DTypeFloat32 {
		out = out.AsType(dtype)
	}
	return out
}

// IsZero reports whether the mask is the zero value (no mask at all).
func (m AttentionMask) IsZero() bool {
	return !m.causal && m.array == nil && m.relaxations == nil
}

// IsCausal reports whether the mask is pure flag-form causal — no
// relaxations and no accumulated array. SDPA dispatches to the
// kernel's "causal" fast path on this; any padding, applier
// contribution, or relaxation falls to the array path.
func (m AttentionMask) IsCausal() bool {
	return m.causal && m.relaxations == nil && m.array == nil
}

// Array returns the accumulated additive tensor, or nil if none.
// Exposed for escape-hatch paths (e.g. a manual matmul that needs
// the raw tensor).
func (m AttentionMask) Array() *mlx.Array { return m.array }

// kLensKey is a comparable encoding of an int32 slice (four bytes
// per element, native endian) so it can live in a struct used as a
// map key. Decode back via Int32s.
type kLensKey string

func newKLensKey(vs []int32) kLensKey {
	if len(vs) == 0 {
		return ""
	}
	buf := make([]byte, len(vs)*4)
	for i, v := range vs {
		binary.NativeEndian.PutUint32(buf[i*4:], uint32(v))
	}
	return kLensKey(buf)
}

// Int32s decodes the key back to a fresh []int32.
func (k kLensKey) Int32s() []int32 {
	if len(k) == 0 {
		return nil
	}
	b := []byte(k)
	out := make([]int32, len(b)/4)
	for i := range out {
		out[i] = int32(binary.NativeEndian.Uint32(b[i*4:]))
	}
	return out
}

func clamp(v, lo, hi int) int {
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}

// QPaddingMask returns an additive [B, 1, L, 1] mask that blocks
// padded query rows (q >= b.SeqQueryLens[i]) across all keys. It is
// logical — independent of whatever layout the cache uses for K.
// Returns the zero mask when every row is full.
func QPaddingMask(b *batch.Batch, dtype mlx.DType) AttentionMask {
	if b == nil || len(b.SeqOffsets) == 0 {
		return AttentionMask{}
	}
	B := len(b.SeqOffsets)
	L := b.InputIDs.Dim(1)

	needed := false
	for i := range B {
		if int(b.SeqQueryLens[i]) < L {
			needed = true
			break
		}
	}
	if !needed {
		return AttentionMask{}
	}

	negInf := float32(math.Inf(-1))
	vals := make([]float32, B*L)
	for i := range B {
		qReal := int(b.SeqQueryLens[i])
		base := i * L
		for q := qReal; q < L; q++ {
			vals[base+q] = negInf
		}
	}
	out := mlx.FromValues(vals, B, 1, L, 1)
	if dtype != mlx.DTypeFloat32 {
		out = out.AsType(dtype)
	}
	return ArrayMask(out)
}

// KPaddingMask returns an additive [B, 1, 1, K] mask that blocks
// padded key columns (k >= kLens[i]) across all queries. Storage-
// dependent: kLens describes where real content ends in physical K,
// so the cache applier is usually the only thing that knows those
// extents. Direct WithKV callers supply their own. Returns the zero
// mask when every row is full.
func KPaddingMask(b *batch.Batch, K int, kLens []int32, dtype mlx.DType) AttentionMask {
	if b == nil || len(b.SeqOffsets) == 0 || len(kLens) == 0 {
		return AttentionMask{}
	}
	B := len(b.SeqOffsets)

	needed := false
	for i := range B {
		if int(kLens[i]) < K {
			needed = true
			break
		}
	}
	if !needed {
		return AttentionMask{}
	}

	negInf := float32(math.Inf(-1))
	vals := make([]float32, B*K)
	for i := range B {
		kReal := int(kLens[i])
		base := i * K
		for k := kReal; k < K; k++ {
			vals[base+k] = negInf
		}
	}
	out := mlx.FromValues(vals, B, 1, 1, K)
	if dtype != mlx.DTypeFloat32 {
		out = out.AsType(dtype)
	}
	return ArrayMask(out)
}

// MaskApplier composes a cache's storage-mask contribution onto a
// fully-composed logical mask (the model mask with QPaddingMask
// already added). The returned mask may live in the applier's own
// coordinate system (e.g. a rotated or compacted K layout), so any
// addition in logical K space must happen before the applier runs.
// SDPA does not add KPaddingMask on this path — the applier owns any
// K-padding its output needs.
//
// Implementations should be concrete struct values whose fields
// capture everything the composition depends on; the value doubles
// as the applier's identity in SDPA's dispatch-cache key. A nil
// MaskApplier means "no storage contribution".
type MaskApplier interface {
	ApplyMask(logical AttentionMask) AttentionMask
}

// KVHistory is the per-forward view a KV cache hands to SDPA:
// post-Update K and V plus an optional MaskApplier that composes
// the cache's storage mask onto the caller's model mask.
type KVHistory struct {
	k, v    *mlx.Array
	applier MaskApplier
}

// NewKVHistory constructs a KVHistory. Pass a nil applier when the
// cache has no storage contribution. See MaskApplier for the
// identity and K-padding rules the applier must follow.
func NewKVHistory(k, v *mlx.Array, applier MaskApplier) *KVHistory {
	return &KVHistory{k: k, v: v, applier: applier}
}

// K returns the post-Update keys tensor.
func (h *KVHistory) K() *mlx.Array { return h.k }

// V returns the post-Update values tensor.
func (h *KVHistory) V() *mlx.Array { return h.v }

// Applier returns the cache's MaskApplier (may be nil).
func (h *KVHistory) Applier() MaskApplier { return h.applier }

// Mask returns the final AttentionMask for this layer's SDPA —
// cache storage restrictions composed onto the caller's fully-
// composed logical mask (model mask plus QPaddingMask).
func (h *KVHistory) Mask(logical AttentionMask) AttentionMask {
	if h.applier == nil {
		return logical
	}
	return h.applier.ApplyMask(logical)
}

// SDPAOption configures a call to ScaledDotProductAttention.
type SDPAOption func(*sdpaConfig)

type sdpaConfig struct {
	// Exactly one of (k,v,kLens) or history supplies keys/values.
	k, v    *mlx.Array
	kLens   []int32
	history *KVHistory

	// Optional model-supplied logical mask.
	mask AttentionMask
}

// WithKV supplies explicit K/V tensors plus per-row real key extents.
// kLens is mandatory — SDPA composes KPaddingMask from it. Pass
// b.SeqQueryLens for no-cache self-attention, or the caller's own
// extents for cross-attention or custom layouts.
func WithKV(k, v *mlx.Array, kLens []int32) SDPAOption {
	return func(c *sdpaConfig) { c.k = k; c.v = v; c.kLens = kLens }
}

// WithKVHistory supplies a cache's per-layer view. The history's
// applier composes any storage restrictions (sliding window,
// storage k-padding, etc.) onto the model-supplied mask. SDPA
// composes QPaddingMask on this path but not KPaddingMask — that's
// the applier's responsibility if the cache needs it.
func WithKVHistory(h *KVHistory) SDPAOption {
	return func(c *sdpaConfig) { c.history = h }
}

// WithMLAHistory supplies a cache's per-layer view for absorbed MLA
// attention: the cache stores [kvLatent, kPE] concatenated along the
// last dim as its keys, and V is the first valueDim positions of
// that same tensor (the kvLatent half). Rebuilds the history with V
// as a prefix slice of K, reusing the original applier.
func WithMLAHistory(h *KVHistory, valueDim int) SDPAOption {
	v := h.K().Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(), mlx.Slice(0, valueDim))
	return WithKVHistory(&KVHistory{k: h.K(), v: v, applier: h.applier})
}

// WithMask supplies the model's logical-coordinate mask.
func WithMask(m AttentionMask) SDPAOption {
	return func(c *sdpaConfig) { c.mask = m }
}

// sdpaDispatch is the resolved kernel call for a given SDPA key —
// either a flag-mode fast path (mode "" or "causal", arr nil) or an
// array-mode call with a materialized tensor. Cached on
// batch.CacheState so sibling layers skip applier composition,
// padding build, and AsArray.
type sdpaDispatch struct {
	mode string
	arr  *mlx.Array
}

// dispatchInputs bundles every value resolve reads and doubles as
// the CacheState map key. All fields are comparable: batch is a
// *batch.Batch pointer, the applier interface is comparable when
// its concrete type is, and kLens is a kLensKey string that hashes
// by content.
//
// Making resolve a method on this struct is the enforcement — any
// new dependency must be added as a field, which automatically
// participates in the map key.
//
// applier and kLens are mutually exclusive by construction:
// WithKVHistory sets applier (which owns any K-padding in its output
// space) and leaves kLens ""; WithKV sets kLens and leaves applier nil.
type dispatchInputs struct {
	batch   *batch.Batch
	mask    AttentionMask
	applier MaskApplier
	kLen    int
	dtype   mlx.DType
	kLens   kLensKey
}

// resolve composes model + padding + storage contributions and
// returns the kernel dispatch decision. Reads only from inputs; any
// new input must be added to dispatchInputs.
//
// Order matters: QPaddingMask is added in logical Q-space before the
// applier runs, so an applier that remaps coordinates receives the
// full logical mask. The applier and KPaddingMask branches are
// mutually exclusive — on the applier path the output may be in a
// remapped K space, so the applier owns any K-padding; on the
// WithKV path kLens describes the direct K tensor, which shares
// logical K space with QPaddingMask.
func (inputs dispatchInputs) resolve() sdpaDispatch {
	mask := inputs.mask.Add(QPaddingMask(inputs.batch, inputs.dtype))

	if inputs.applier != nil {
		mask = inputs.applier.ApplyMask(mask)
	} else if inputs.kLens != "" {
		mask = mask.Add(KPaddingMask(inputs.batch, inputs.kLen, inputs.kLens.Int32s(), inputs.dtype))
	}

	switch {
	case mask.IsZero():
		return sdpaDispatch{mode: ""}
	case mask.IsCausal():
		if inputs.batch.InputIDs.Dim(1) == 1 {
			// At L=1 the causal "k > q" constraint is redundant -
			// drop it so the kernel dispatches to the no-mask fast path.
			return sdpaDispatch{mode: ""}
		} else {
			return sdpaDispatch{mode: "causal"}
		}
	default:
		return sdpaDispatch{mode: "array", arr: mask.AsArray(inputs.batch, inputs.kLen, inputs.dtype)}
	}
}

// ScaledDotProductAttention runs the fast SDPA kernel against q and
// the keys/values supplied via exactly one of WithKV or
// WithKVHistory. b is the per-forward batch that scopes the dispatch
// cache and supplies SeqOffsets / SeqQueryLens for padding-mask
// composition; it is required. Dispatch:
//
//   - IsZero mask: mode="" (no mask).
//   - IsCausal mask: mode="causal" (kernel fast path).
//   - otherwise: mode="array" with a tensor built by AsArray.
//
// The dispatch decision is memoized on b.CacheState so sibling SDPA
// calls with matching inputs skip applier composition, padding
// build, and AsArray, and share any materialized tensor.
//
// Panics if both WithKV and WithKVHistory are supplied, or if
// neither is supplied.
func ScaledDotProductAttention(b *batch.Batch, q *mlx.Array, scale float32, opts ...SDPAOption) *mlx.Array {
	var cfg sdpaConfig
	for _, opt := range opts {
		opt(&cfg)
	}

	haveKV := cfg.k != nil || cfg.v != nil
	haveHistory := cfg.history != nil
	if haveKV && haveHistory {
		panic("nn.ScaledDotProductAttention: WithKV and WithKVHistory are mutually exclusive")
	}
	if !haveKV && !haveHistory {
		panic("nn.ScaledDotProductAttention: no keys/values supplied (use WithKV or WithKVHistory)")
	}

	k, v := cfg.k, cfg.v
	kLens := cfg.kLens
	var applier MaskApplier
	if cfg.history != nil {
		k = cfg.history.K()
		v = cfg.history.V()
		applier = cfg.history.Applier()
	}
	if haveKV && kLens == nil {
		panic("nn.ScaledDotProductAttention: WithKV requires kLens")
	}

	inputs := dispatchInputs{
		batch:   b,
		mask:    cfg.mask,
		applier: applier,
		kLen:    k.Dim(2),
		dtype:   k.DType(),
		kLens:   newKLensKey(kLens),
	}

	if cached, ok := b.CacheState.Get(inputs); ok {
		d := cached.(sdpaDispatch)
		return mlx.FastScaledDotProductAttention(q, k, v, scale, d.mode, d.arr)
	}

	d := inputs.resolve()
	b.CacheState.Put(inputs, d)
	return mlx.FastScaledDotProductAttention(q, k, v, scale, d.mode, d.arr)
}
