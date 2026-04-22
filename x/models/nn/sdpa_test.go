package nn

import (
	"math"
	"testing"

	"github.com/ollama/ollama/x/mlxrunner/batch"
	"github.com/ollama/ollama/x/mlxrunner/mlx"
)

// newBatch constructs a synthetic batch for mask/SDPA tests.
// seqOffsets defines B (length of slice) and each row's absolute start;
// L is the padded query length along InputIDs's second axis;
// qLens is per-row real query length (defaults to all L if nil).
func newBatch(seqOffsets []int32, L int, qLens []int32) *batch.Batch {
	B := len(seqOffsets)
	if qLens == nil {
		qLens = make([]int32, B)
		for i := range qLens {
			qLens[i] = int32(L)
		}
	}
	// InputIDs values don't matter for masking, only the shape.
	ids := mlx.FromValues(make([]int32, B*L), B, L)
	return &batch.Batch{
		InputIDs:     ids,
		SeqOffsets:   seqOffsets,
		SeqQueryLens: qLens,
	}
}

func TestAttentionMaskZero(t *testing.T) {
	skipIfNoMLX(t)
	var m AttentionMask
	if !m.IsZero() {
		t.Fatal("zero value should report IsZero")
	}
	if m.IsCausal() {
		t.Fatal("zero value should not report IsCausal")
	}
	if m.Array() != nil {
		t.Fatal("zero value Array() should be nil")
	}
	if m.AsArray(nil, 1, mlx.DTypeFloat32) != nil {
		t.Fatal("zero value AsArray should be nil")
	}
}

func TestAttentionMaskCausalFlag(t *testing.T) {
	skipIfNoMLX(t)
	m := CausalMask()
	if !m.IsCausal() {
		t.Fatal("CausalMask should report IsCausal")
	}
	if m.IsZero() {
		t.Fatal("CausalMask should not report IsZero")
	}
	if m.Array() != nil {
		t.Fatal("CausalMask flag should have nil Array")
	}
}

func TestAttentionMaskAsArrayCausal(t *testing.T) {
	skipIfNoMLX(t)
	L, K := 4, 6
	b := newBatch([]int32{2}, L, nil)
	arr := CausalMask().AsArray(b, K, mlx.DTypeFloat32)
	if arr == nil {
		t.Fatal("CausalMask AsArray should return a tensor")
	}
	dims := arr.Dims()
	if len(dims) != 4 || dims[0] != 1 || dims[1] != 1 || dims[2] != L || dims[3] != K {
		t.Fatalf("want shape [1,1,%d,%d], got %v", L, K, dims)
	}
	mlx.Eval(arr)
	got := arr.Floats()
	negInf := float32(math.Inf(-1))
	want := make([]float32, L*K)
	for q := range L {
		absQ := int(b.SeqOffsets[0]) + q
		for k := range K {
			if k > absQ {
				want[q*K+k] = negInf
			}
		}
	}
	for i := range want {
		if !sameF(got[i], want[i]) {
			t.Fatalf("index %d: want %v, got %v", i, want[i], got[i])
		}
	}
}

func TestAttentionMaskRelaxLazy(t *testing.T) {
	skipIfNoMLX(t)
	m := CausalMask().
		Relax(0, 1, 3, 2, 5).
		Relax(0, 0, 2, 1, 4)
	if m.Array() != nil {
		t.Fatal("Relax should not materialize a tensor")
	}
	if m.IsCausal() {
		t.Fatal("mask with relaxations should not be pure causal")
	}
	if m.IsZero() {
		t.Fatal("mask with relaxations should not be zero")
	}
}

func TestAttentionMaskRelaxFullyCausalDropped(t *testing.T) {
	skipIfNoMLX(t)
	// Rect q in [5, 7), k in [0, 3): every (q, k) satisfies k <= q,
	// so causal already allows all positions — relaxation is a no-op.
	m := CausalMask().Relax(0, 5, 7, 0, 3)
	if !m.IsCausal() {
		t.Fatal("relaxation fully under causal should leave IsCausal() true")
	}
}

func TestAttentionMaskRelaxEmptyRectDropped(t *testing.T) {
	skipIfNoMLX(t)
	if !CausalMask().Relax(0, 2, 2, 0, 3).IsCausal() {
		t.Fatal("empty Q rect should be dropped")
	}
	if !CausalMask().Relax(0, 0, 3, 2, 2).IsCausal() {
		t.Fatal("empty K rect should be dropped")
	}
}

func TestAttentionMaskAsArrayWithRelax(t *testing.T) {
	skipIfNoMLX(t)
	L, K := 4, 6
	b := newBatch([]int32{0}, L, nil)
	arr := CausalMask().Relax(0, 1, 3, 2, 5).AsArray(b, K, mlx.DTypeFloat32)
	if arr == nil {
		t.Fatal("expected tensor")
	}
	mlx.Eval(arr)
	got := arr.Floats()
	negInf := float32(math.Inf(-1))
	want := make([]float32, L*K)
	for q := range L {
		for k := range K {
			if k > q {
				want[q*K+k] = negInf
			}
		}
	}
	for q := 1; q < 3; q++ {
		for k := 2; k < 5; k++ {
			want[q*K+k] = 0
		}
	}
	for i := range want {
		if !sameF(got[i], want[i]) {
			t.Fatalf("index %d: want %v, got %v", i, want[i], got[i])
		}
	}
}

func TestAttentionMaskAsArrayPerRow(t *testing.T) {
	skipIfNoMLX(t)
	L, K := 3, 5
	b := newBatch([]int32{0, 2}, L, nil)
	m := CausalMask().
		Relax(0, 0, 2, 0, 3).
		Relax(1, 3, 5, 2, 5)
	arr := m.AsArray(b, K, mlx.DTypeFloat32)
	if arr == nil {
		t.Fatal("expected tensor")
	}
	dims := arr.Dims()
	if dims[0] != 2 {
		t.Fatalf("expected batch dim 2, got %v", dims)
	}
	mlx.Eval(arr)
	got := arr.Floats()
	negInf := float32(math.Inf(-1))

	want := make([]float32, 2*L*K)
	for bi, off := range b.SeqOffsets {
		for q := range L {
			absQ := int(off) + q
			for k := range K {
				if k > absQ {
					want[bi*L*K+q*K+k] = negInf
				}
			}
		}
	}
	for q := range 2 {
		for k := range 3 {
			want[0*L*K+q*K+k] = 0
		}
	}
	for q := 1; q < 3; q++ {
		for k := 2; k < 5; k++ {
			want[1*L*K+q*K+k] = 0
		}
	}
	for i := range want {
		if !sameF(got[i], want[i]) {
			t.Fatalf("index %d: want %v, got %v", i, want[i], got[i])
		}
	}
}

func TestQPaddingMask(t *testing.T) {
	skipIfNoMLX(t)
	L := 4
	// Row 0 fully real; row 1 has 2 real queries.
	b := newBatch([]int32{0, 0}, L, []int32{int32(L), 2})
	m := QPaddingMask(b, mlx.DTypeFloat32)
	if m.Array() == nil {
		t.Fatal("expected q-padding tensor")
	}
	mlx.Eval(m.Array())
	got := m.Array().Floats()
	negInf := float32(math.Inf(-1))
	want := make([]float32, 2*L)
	// Row 0: no blocking; row 1: q >= 2 blocked.
	for q := 2; q < L; q++ {
		want[1*L+q] = negInf
	}
	for i := range want {
		if !sameF(got[i], want[i]) {
			t.Fatalf("index %d: want %v, got %v", i, want[i], got[i])
		}
	}
}

func TestKPaddingMask(t *testing.T) {
	skipIfNoMLX(t)
	K := 5
	// Row 0 full keys; row 1 has 3 real keys.
	b := newBatch([]int32{0, 0}, 4, nil)
	kLens := []int32{int32(K), 3}
	m := KPaddingMask(b, K, kLens, mlx.DTypeFloat32)
	if m.Array() == nil {
		t.Fatal("expected k-padding tensor")
	}
	mlx.Eval(m.Array())
	got := m.Array().Floats()
	negInf := float32(math.Inf(-1))
	want := make([]float32, 2*K)
	for k := 3; k < K; k++ {
		want[1*K+k] = negInf
	}
	for i := range want {
		if !sameF(got[i], want[i]) {
			t.Fatalf("index %d: want %v, got %v", i, want[i], got[i])
		}
	}
}

func TestQPaddingMaskZeroWhenFull(t *testing.T) {
	skipIfNoMLX(t)
	b := newBatch([]int32{0}, 4, nil)
	m := QPaddingMask(b, mlx.DTypeFloat32)
	if !m.IsZero() {
		t.Fatal("QPaddingMask at full queries should be zero")
	}
}

func TestKPaddingMaskZeroWhenFull(t *testing.T) {
	skipIfNoMLX(t)
	K := 4
	b := newBatch([]int32{0}, 4, nil)
	kLens := []int32{int32(K)}
	m := KPaddingMask(b, K, kLens, mlx.DTypeFloat32)
	if !m.IsZero() {
		t.Fatal("KPaddingMask at full keys should be zero")
	}
}

func TestAttentionMaskCombineCausal(t *testing.T) {
	skipIfNoMLX(t)
	var z AttentionMask
	got := z.Add(CausalMask())
	if !got.IsCausal() {
		t.Fatal("zero + CausalMask should be pure causal")
	}
	got = CausalMask().Add(z)
	if !got.IsCausal() {
		t.Fatal("CausalMask + zero should be pure causal")
	}
	got = CausalMask().Add(CausalMask())
	if !got.IsCausal() {
		t.Fatal("causal + causal should stay pure causal")
	}
}

func TestAttentionMaskCombineArrays(t *testing.T) {
	skipIfNoMLX(t)
	a := mlx.FromValues([]float32{0, 0, 0, 0}, 1, 1, 2, 2)
	bb := mlx.FromValues([]float32{1, 2, 3, 4}, 1, 1, 2, 2)
	sum := ArrayMask(a).Add(ArrayMask(bb))
	if sum.Array() == nil {
		t.Fatal("array + array should produce array")
	}
	mlx.Eval(sum.Array())
	got := sum.Array().Floats()
	want := []float32{1, 2, 3, 4}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("index %d: want %v, got %v", i, want[i], got[i])
		}
	}
}

func TestAttentionMaskArrayMaskAsArray(t *testing.T) {
	skipIfNoMLX(t)
	a := mlx.FromValues([]float32{1, 2, 3, 4}, 1, 1, 2, 2)
	m := ArrayMask(a)
	if m.AsArray(nil, 99, mlx.DTypeFloat32) != a {
		t.Fatal("ArrayMask (no query padding) AsArray should return stored array unchanged")
	}
}

func TestAttentionMaskRelaxPanicOnArray(t *testing.T) {
	skipIfNoMLX(t)
	a := mlx.FromValues([]float32{0}, 1, 1, 1, 1)
	defer func() {
		if r := recover(); r == nil {
			t.Fatal("Relax on ArrayMask should panic")
		}
	}()
	ArrayMask(a).Relax(0, 0, 1, 0, 1)
}

func TestAttentionMaskRelaxPanicOnZero(t *testing.T) {
	skipIfNoMLX(t)
	defer func() {
		if r := recover(); r == nil {
			t.Fatal("Relax on zero mask should panic")
		}
	}()
	var z AttentionMask
	z.Relax(0, 0, 1, 0, 1)
}

func sameF(a, b float32) bool {
	if math.IsInf(float64(a), -1) && math.IsInf(float64(b), -1) {
		return true
	}
	return a == b
}

func sdpaInputs(L, K int) (q, k, v *mlx.Array) {
	q = mlx.FromValues(make([]float32, 1*1*L*4), 1, 1, L, 4)
	k = mlx.FromValues(make([]float32, 1*1*K*4), 1, 1, K, 4)
	v = mlx.FromValues(make([]float32, 1*1*K*4), 1, 1, K, 4)
	return
}

func TestSDPACausalParity(t *testing.T) {
	skipIfNoMLX(t)
	L, K := 4, 4
	q, k, v := sdpaInputs(L, K)
	b := newBatch([]int32{int32(K - L)}, L, nil)
	got := ScaledDotProductAttention(b, q, 1.0,
		WithKV(k, v, []int32{int32(K)}),
		WithMask(CausalMask()),
	)
	want := mlx.FastScaledDotProductAttention(q, k, v, 1.0, "causal", nil)
	mlx.Eval(got, want)
	gs, ws := got.Floats(), want.Floats()
	for i := range ws {
		if gs[i] != ws[i] {
			t.Fatalf("index %d: want %v, got %v", i, ws[i], gs[i])
		}
	}
}

func TestSDPAZeroMaskParity(t *testing.T) {
	skipIfNoMLX(t)
	L, K := 4, 4
	q, k, v := sdpaInputs(L, K)
	b := newBatch([]int32{0}, L, nil)
	got := ScaledDotProductAttention(b, q, 1.0, WithKV(k, v, []int32{int32(K)}))
	want := mlx.FastScaledDotProductAttention(q, k, v, 1.0, "", nil)
	mlx.Eval(got, want)
	gs, ws := got.Floats(), want.Floats()
	for i := range ws {
		if gs[i] != ws[i] {
			t.Fatalf("index %d: want %v, got %v", i, ws[i], gs[i])
		}
	}
}

func TestSDPAArrayMaskParity(t *testing.T) {
	skipIfNoMLX(t)
	L, K := 3, 3
	q, k, v := sdpaInputs(L, K)
	b := newBatch([]int32{0}, L, nil)
	mask := mlx.FromValues([]float32{
		0, -1, -1,
		0, 0, -1,
		0, 0, 0,
	}, 1, 1, 3, 3)
	got := ScaledDotProductAttention(b, q, 1.0,
		WithKV(k, v, []int32{int32(K)}),
		WithMask(ArrayMask(mask)),
	)
	want := mlx.FastScaledDotProductAttention(q, k, v, 1.0, "array", mask)
	mlx.Eval(got, want)
	gs, ws := got.Floats(), want.Floats()
	for i := range ws {
		if gs[i] != ws[i] {
			t.Fatalf("index %d: want %v, got %v", i, ws[i], gs[i])
		}
	}
}

func TestSDPARelaxMaskMaterializes(t *testing.T) {
	skipIfNoMLX(t)
	L, K := 3, 5
	q, k, v := sdpaInputs(L, K)
	b := newBatch([]int32{int32(K - L)}, L, nil)
	got := ScaledDotProductAttention(b, q, 1.0,
		WithKV(k, v, []int32{int32(K)}),
		WithMask(CausalMask().Relax(0, 3, 5, 2, 5)),
	)
	ref := CausalMask().Relax(0, 3, 5, 2, 5).AsArray(b, K, k.DType())
	want := mlx.FastScaledDotProductAttention(q, k, v, 1.0, "array", ref)
	mlx.Eval(got, want)
	gs, ws := got.Floats(), want.Floats()
	for i := range ws {
		if gs[i] != ws[i] {
			t.Fatalf("index %d: want %v, got %v", i, ws[i], gs[i])
		}
	}
}

func TestSDPAPanicsWithBothKVAndHistory(t *testing.T) {
	skipIfNoMLX(t)
	L := 3
	q, k, v := sdpaInputs(L, L)
	b := newBatch([]int32{0}, L, nil)
	history := NewKVHistory(k, v, nil)
	defer func() {
		if r := recover(); r == nil {
			t.Fatal("expected panic when both WithKV and WithKVHistory are supplied")
		}
	}()
	ScaledDotProductAttention(b, q, 1.0, WithKV(k, v, []int32{int32(L)}), WithKVHistory(history))
}

type capturingApplier struct {
	got    *AttentionMask
	output AttentionMask
}

func (c *capturingApplier) ApplyMask(m AttentionMask) AttentionMask {
	*c.got = m
	return c.output
}

func TestSDPAKVHistoryMaskTranslation(t *testing.T) {
	skipIfNoMLX(t)
	L, K := 3, 3
	q, k, v := sdpaInputs(L, K)
	b := newBatch([]int32{int32(K - L)}, L, nil)
	var maskArg AttentionMask
	applier := &capturingApplier{got: &maskArg, output: CausalMask()}
	history := NewKVHistory(k, v, applier)
	_ = ScaledDotProductAttention(b, q, 1.0,
		WithKVHistory(history),
		WithMask(AttentionMask{}),
	)
	if !maskArg.IsZero() {
		t.Fatal("expected history to receive caller's zero mask")
	}
}

func TestSDPAMLAHistorySlicesVFromK(t *testing.T) {
	skipIfNoMLX(t)
	L, D, valueDim := 2, 5, 3
	kBuf := make([]float32, 1*1*L*D)
	for i := range kBuf {
		kBuf[i] = float32(i) + 1
	}
	k := mlx.FromValues(kBuf, 1, 1, L, D)
	v := mlx.Zeros(mlx.DTypeFloat32, 1, 1, L, valueDim)
	history := NewKVHistory(k, v, nil)

	q := mlx.Zeros(mlx.DTypeFloat32, 1, 1, L, D)
	b := newBatch([]int32{0}, L, nil)
	got := ScaledDotProductAttention(b, q, 1.0,
		WithMLAHistory(history, valueDim),
	)
	vRef := k.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(), mlx.Slice(0, valueDim))
	want := mlx.FastScaledDotProductAttention(q, k, vRef, 1.0, "", nil)
	mlx.Eval(got, want)
	gs, ws := got.Floats(), want.Floats()
	for i := range ws {
		if gs[i] != ws[i] {
			t.Fatalf("index %d: want %v, got %v", i, ws[i], gs[i])
		}
	}
}

func TestSDPAPanicsWithoutKV(t *testing.T) {
	skipIfNoMLX(t)
	q := mlx.FromValues(make([]float32, 4), 1, 1, 1, 4)
	b := newBatch([]int32{0}, 1, nil)
	defer func() {
		if r := recover(); r == nil {
			t.Fatal("expected panic when no K/V supplied")
		}
	}()
	ScaledDotProductAttention(b, q, 1.0)
}
