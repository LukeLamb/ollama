package cache

import (
	"math"
	"testing"

	"github.com/ollama/ollama/x/mlxrunner/batch"
	"github.com/ollama/ollama/x/mlxrunner/mlx"
	"github.com/ollama/ollama/x/models/nn"
)

func newKVBatch(L int) *batch.Batch {
	return &batch.Batch{
		InputIDs:     mlx.Zeros(mlx.DTypeInt32, 1, L),
		SeqOffsets:   []int32{0},
		SeqQueryLens: []int32{int32(L)},
	}
}

func TestKVCacheUpdateMaskPassthroughZero(t *testing.T) {
	skipIfNoMLX(t)
	c := NewKVCache()
	L := 4
	b := newKVBatch(L)
	k := mlx.Zeros(mlx.DTypeFloat16, 1, 2, L, 8)
	v := mlx.Zeros(mlx.DTypeFloat16, 1, 2, L, 8)
	h := c.Update(b, k, v)
	if h == nil {
		t.Fatal("Update returned nil")
	}
	if h.K() == nil || h.V() == nil {
		t.Fatal("history K/V should be populated")
	}
	// KVCache does not substitute causal — a caller who didn't pass
	// a model mask gets the zero mask back. Causal is the caller's
	// choice (pass nn.CausalMask() explicitly for it).
	m := h.Mask(nn.AttentionMask{})
	if !m.IsZero() {
		t.Fatal("expected zero mask passthrough when caller passes zero")
	}
}

func TestKVCacheUpdateMaskPassthroughCausal(t *testing.T) {
	skipIfNoMLX(t)
	c := NewKVCache()
	L := 4
	b := newKVBatch(L)
	k := mlx.Zeros(mlx.DTypeFloat16, 1, 2, L, 8)
	v := mlx.Zeros(mlx.DTypeFloat16, 1, 2, L, 8)
	h := c.Update(b, k, v)
	m := h.Mask(nn.CausalMask())
	if !m.IsCausal() {
		t.Fatal("caller-supplied CausalMask should pass through unchanged")
	}
}

func TestKVCacheUpdateMaskPassthroughModel(t *testing.T) {
	skipIfNoMLX(t)
	c := NewKVCache()
	L := 4
	b := newKVBatch(L)
	k := mlx.Zeros(mlx.DTypeFloat16, 1, 2, L, 8)
	v := mlx.Zeros(mlx.DTypeFloat16, 1, 2, L, 8)
	h := c.Update(b, k, v)
	// Vision-style model mask: CausalMask + relaxation.
	model := nn.CausalMask().Relax(0, 0, 2, 0, 2)
	m := h.Mask(model)
	// KVCache has no storage restriction — the cache hands back the
	// model mask unchanged (array nil / relaxations slice present).
	if m.Array() != nil {
		t.Fatal("KVCache should not materialize a tensor in its Mask()")
	}
	if m.IsZero() {
		t.Fatal("non-zero model mask should stay non-zero through KVCache")
	}
}

func TestKVCacheUpdateDecodeNoMask(t *testing.T) {
	skipIfNoMLX(t)
	c := NewKVCache()
	// Seed with a few tokens so decode has history.
	L0 := 4
	b0 := newKVBatch(L0)
	k0 := mlx.Zeros(mlx.DTypeFloat16, 1, 2, L0, 8)
	v0 := mlx.Zeros(mlx.DTypeFloat16, 1, 2, L0, 8)
	c.Update(b0, k0, v0)

	// Decode step.
	b := &batch.Batch{
		InputIDs:     mlx.Zeros(mlx.DTypeInt32, 1, 1),
		SeqOffsets:   []int32{int32(L0)},
		SeqQueryLens: []int32{1},
	}
	k := mlx.Zeros(mlx.DTypeFloat16, 1, 2, 1, 8)
	v := mlx.Zeros(mlx.DTypeFloat16, 1, 2, 1, 8)
	h := c.Update(b, k, v)
	m := h.Mask(nn.AttentionMask{})
	if !m.IsZero() {
		t.Fatal("expected zero mask for decode with no model mask")
	}
}

func TestRotatingKVCacheUpdatePrefillMask(t *testing.T) {
	skipIfNoMLX(t)
	// With an explicit CausalMask from the caller, the rotating
	// cache's storage Add produces the sliding-window causal mask
	// that gemma4's pre-change buildCausalMaskWindow produced.
	window := 4
	c := NewRotatingKVCache(window)
	L := 6
	b := newKVBatch(L)
	k := mlx.Zeros(mlx.DTypeFloat16, 1, 2, L, 8)
	v := mlx.Zeros(mlx.DTypeFloat16, 1, 2, L, 8)
	h := c.Update(b, k, v)
	m := h.Mask(nn.CausalMask())
	kLen := h.K().Dim(2)
	arr := m.AsArray(b, kLen, mlx.DTypeFloat32)
	if arr == nil {
		t.Fatal("rotating prefill with CausalMask should materialize an array mask")
	}
	mlx.Eval(arr)
	got := arr.Floats()
	// Reference: sliding causal mask over (L, kLen=L, window).
	negInf := float32(math.Inf(-1))
	want := make([]float32, L*kLen)
	for q := range L {
		absQ := q // SeqOffsets[0] == 0
		lo := max(absQ-window+1, 0)
		for k := range kLen {
			if k > absQ || k < lo {
				want[q*kLen+k] = negInf
			}
		}
	}
	for i := range want {
		gotVal, wantVal := got[i], want[i]
		if math.IsInf(float64(gotVal), -1) && math.IsInf(float64(wantVal), -1) {
			continue
		}
		if gotVal != wantVal {
			t.Fatalf("index %d: want %v, got %v", i, wantVal, gotVal)
		}
	}
}

func TestRotatingKVCacheUpdateZeroModelMaskIsWindowOnly(t *testing.T) {
	skipIfNoMLX(t)
	// Without a caller-supplied model mask, the rotating cache
	// applies only its storage restriction — the window — not causal.
	// Positions above the diagonal are valid (0), not -inf.
	window := 4
	c := NewRotatingKVCache(window)
	L := 6
	b := newKVBatch(L)
	k := mlx.Zeros(mlx.DTypeFloat16, 1, 2, L, 8)
	v := mlx.Zeros(mlx.DTypeFloat16, 1, 2, L, 8)
	h := c.Update(b, k, v)
	m := h.Mask(nn.AttentionMask{})
	if m.Array() == nil {
		t.Fatal("rotating prefill should still produce an array mask for the window")
	}
	asF32 := m.Array().AsType(mlx.DTypeFloat32)
	mlx.Eval(asF32)
	got := asF32.Floats()
	kLen := h.K().Dim(2)
	// Pick an above-diagonal position inside the window and confirm
	// it's valid (0), not -inf.
	q, kIdx := 0, kLen-1 // q=0, k=last → above diagonal, outside window
	// With q=0 (no model causal), k=kLen-1=5 should be blocked by
	// the window because absQ=0 and window is 4: lo = max(0-3, 0) = 0,
	// no restriction for q=0. Pick q=0, k inside window instead: k=0
	// is inside window, should be 0 (valid).
	if math.IsInf(float64(got[q*kLen+0]), -1) {
		t.Fatalf("in-window in-diagonal-or-above position (%d,%d) should be valid; got -inf", q, 0)
	}
	// q=0, k=kLen-1: window lo = 0-4+1 = -3 clamped to 0 — no block.
	// So this should also be valid (above diagonal but window doesn't
	// restrict for q=0 yet).
	if math.IsInf(float64(got[q*kLen+kIdx]), -1) {
		t.Fatalf("above-diagonal position (%d,%d) should be valid without caller causal; got -inf", q, kIdx)
	}
}

func TestRotatingKVCacheUpdateRelaxSurvives(t *testing.T) {
	skipIfNoMLX(t)
	// With a model mask that relaxes an image span, the rotating
	// cache's storage mask (window-only) must leave the relaxed
	// positions valid where they fall inside the window. The
	// previous incarnation folded causal into the storage mask,
	// which would re-block those positions via Add.
	window := 4
	c := NewRotatingKVCache(window)
	L, kvH, d := 6, 2, 8
	b := newKVBatch(L)
	k := mlx.Zeros(mlx.DTypeFloat16, 1, kvH, L, d)
	v := mlx.Zeros(mlx.DTypeFloat16, 1, kvH, L, d)
	h := c.Update(b, k, v)

	// Model mask: causal with q in [1..4), k in [2..5) relaxed.
	model := nn.CausalMask().Relax(0, 1, 4, 2, 5)
	m := h.Mask(model)
	kLen := h.K().Dim(2)
	arr := m.AsArray(b, kLen, mlx.DTypeFloat32)
	if arr == nil {
		t.Fatal("expected array mask after Add with window")
	}
	mlx.Eval(arr)
	got := arr.Floats()

	off := 0 // SeqOffsets[0] == 0

	// At least one relaxed position should come back as 0 (attend)
	// rather than -inf — otherwise the window clobbered it.
	relaxed := 0
	for q := 1; q < 4; q++ {
		absQ := off + q
		inWindow := max(absQ-window+1, 0)
		for k := 2; k < 5; k++ {
			if k >= inWindow && k < kLen && !math.IsInf(float64(got[q*kLen+k]), -1) {
				relaxed++
			}
		}
	}
	if relaxed == 0 {
		t.Fatal("no relaxed position survived; storage mask likely clobbered relax")
	}
}

func TestRotatingKVCacheUpdateCacheStateDedup(t *testing.T) {
	skipIfNoMLX(t)
	window := 8
	c1 := NewRotatingKVCache(window)
	c2 := NewRotatingKVCache(window)
	L := 4
	b := newKVBatch(L)
	k1 := mlx.Zeros(mlx.DTypeFloat16, 1, 2, L, 8)
	v1 := mlx.Zeros(mlx.DTypeFloat16, 1, 2, L, 8)
	k2 := mlx.Zeros(mlx.DTypeFloat16, 1, 2, L, 8)
	v2 := mlx.Zeros(mlx.DTypeFloat16, 1, 2, L, 8)
	h1 := c1.Update(b, k1, v1)
	h2 := c2.Update(b, k2, v2)
	m1 := h1.Mask(nn.AttentionMask{})
	m2 := h2.Mask(nn.AttentionMask{})
	if m1.Array() != m2.Array() {
		t.Fatal("identical rotating caches + same CacheState should share the mask tensor")
	}
}

// TestSDPAOverKVHistoryInterop threads a real *KVHistory through
// nn.ScaledDotProductAttention to confirm the nn.KVSource interface
// is satisfied structurally and the composed mask reaches the
// kernel.
func TestSDPAOverKVHistoryInterop(t *testing.T) {
	skipIfNoMLX(t)
	L, H, D := 4, 2, 8
	c := NewKVCache()
	b := newKVBatch(L)
	k := mlx.Zeros(mlx.DTypeFloat16, 1, H, L, D)
	v := mlx.Zeros(mlx.DTypeFloat16, 1, H, L, D)
	h := c.Update(b, k, v)

	q := mlx.Zeros(mlx.DTypeFloat16, 1, H, L, D)
	out := nn.ScaledDotProductAttention(b, q, 1.0,
		nn.WithKVHistory(h),
		nn.WithMask(nn.CausalMask()),
	)
	if out == nil {
		t.Fatal("SDPA returned nil")
	}
	mlx.Eval(out)
}

func TestRecurrentCacheGetLazyInit(t *testing.T) {
	skipIfNoMLX(t)
	c := NewRecurrentCache(3, 4, 2, 4, 4)
	b := &batch.Batch{
		InputIDs:     mlx.Zeros(mlx.DTypeInt32, 1, 1),
		SeqOffsets:   []int32{0},
		SeqQueryLens: []int32{1},
	}
	h := c.Get(b, mlx.DTypeBFloat16)
	if c.Offset() != 0 {
		t.Fatalf("Get should not advance; got offset %d", c.Offset())
	}
	if h.ConvState() == nil || h.DeltaState() == nil {
		t.Fatal("history should expose conv/delta tensors")
	}
	if got := h.ConvState().DType(); got != mlx.DTypeBFloat16 {
		t.Fatalf("conv state dtype = %v, want %v", got, mlx.DTypeBFloat16)
	}
	if got := h.DeltaState().DType(); got != mlx.DTypeBFloat16 {
		t.Fatalf("delta state dtype = %v, want %v", got, mlx.DTypeBFloat16)
	}
}

func TestRecurrentCachePutAdvances(t *testing.T) {
	skipIfNoMLX(t)
	c := NewRecurrentCache(3, 4, 2, 4, 4)
	b := &batch.Batch{InputIDs: mlx.Zeros(mlx.DTypeInt32, 1, 2)}
	newConv := mlx.Zeros(mlx.DTypeFloat16, 1, 3, 4)
	newDelta := mlx.Zeros(mlx.DTypeFloat16, 1, 2, 4, 4)
	c.Put(b, newConv, newDelta)
	if c.Offset() != 2 {
		t.Fatalf("cache offset not advanced: %d", c.Offset())
	}
}
