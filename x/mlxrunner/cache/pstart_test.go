package cache

import (
	"math"
	"testing"

	"github.com/ollama/ollama/x/mlxrunner/batch"
	"github.com/ollama/ollama/x/mlxrunner/mlx"
	"github.com/ollama/ollama/x/models/nn"
)

// batchFor returns a synthetic Batch with a single row at the given
// starting position and query length L.
func batchFor(off int32, L int) *batch.Batch {
	ids := mlx.FromValues(make([]int32, L), 1, L)
	return &batch.Batch{
		InputIDs:     ids,
		SeqOffsets:   []int32{off},
		SeqQueryLens: []int32{int32(L)},
	}
}

// TestBuildWindowTensorPStart verifies that buildWindowTensor's column
// indexing shifts by pStart when storage doesn't start at position 0
// — i.e. a chunked prefill on top of an already-trimmed rotating
// cache. With off=10, L=2, K=5 we have pStart=7 and window=4, so q=0
// (position 10) blocks nothing and q=1 (position 11) blocks exactly
// col 0 (the position-7 slot, outside the [8,11] window).
func TestBuildWindowTensorPStart(t *testing.T) {
	skipIfNoMLX(t)

	const K, window = 5, 4
	L := 2
	b := batchFor(10, L)

	arr := buildWindowTensor(b, K, window, mlx.DTypeFloat32)
	if arr == nil {
		t.Fatal("expected a non-nil window tensor")
	}
	mlx.Eval(arr)
	got := arr.Floats()

	negInf := float32(math.Inf(-1))
	want := make([]float32, L*K)
	want[1*K+0] = negInf // q=1 blocks col 0 only

	if len(got) != len(want) {
		t.Fatalf("shape mismatch: got %d floats, want %d", len(got), len(want))
	}
	for i := range want {
		if !sameF(got[i], want[i]) {
			t.Fatalf("index %d: want %v, got %v", i, want[i], got[i])
		}
	}
}

// TestBuildWindowTensorFreshStartUnchanged verifies the pStart=0 case
// matches the pre-refactor behavior: with off=0, L=6, K=6, window=3
// the first three queries block nothing and q=3..5 block an expanding
// left edge.
func TestBuildWindowTensorFreshStartUnchanged(t *testing.T) {
	skipIfNoMLX(t)

	const K, window = 6, 3
	L := 6
	b := batchFor(0, L)

	arr := buildWindowTensor(b, K, window, mlx.DTypeFloat32)
	if arr == nil {
		t.Fatal("expected a non-nil window tensor")
	}
	mlx.Eval(arr)
	got := arr.Floats()

	negInf := float32(math.Inf(-1))
	want := make([]float32, L*K)
	for q := range L {
		absQ := q
		lo := absQ - window + 1
		for k := range K {
			if k < lo {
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

// TestGatherRingColsPermutation exercises the ring-to-logical gather
// directly. For ringIdx=3, K=4 the logical→storage permutation maps
// storage col s to logical col (s-3+4) mod 4, i.e. [1, 2, 3, 0] —
// so a logical-order row [10, 20, 30, 40] becomes [20, 30, 40, 10]
// in storage order.
func TestGatherRingColsPermutation(t *testing.T) {
	skipIfNoMLX(t)

	const K = 4
	in := mlx.FromValues([]float32{10, 20, 30, 40}, 1, 1, 1, K)

	out := gatherRingCols(in, 3, K)
	mlx.Eval(out)
	got := out.Floats()
	want := []float32{20, 30, 40, 10}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("index %d: want %v, got %v", i, want[i], got[i])
		}
	}
}

// TestGatherRingColsIdentity confirms the no-wrap / wrap-to-start
// cases bypass the slice+concat and return the input unchanged.
func TestGatherRingColsIdentity(t *testing.T) {
	skipIfNoMLX(t)

	const K = 4
	in := mlx.FromValues([]float32{1, 2, 3, 4}, 1, 1, 1, K)

	if gatherRingCols(in, 0, K) != in {
		t.Fatal("ringIdx=0 should return the input unchanged")
	}
	if gatherRingCols(in, K, K) != in {
		t.Fatal("ringIdx=K should return the input unchanged")
	}
}

// TestGatherRingColsBroadcastK covers masks whose K axis broadcasts
// (dim 3 == 1, e.g. Q-padding-shaped [B, 1, L, 1]). The permutation
// is a no-op under broadcast, and the slice-and-concat path would
// otherwise try to index beyond dim size 1.
func TestGatherRingColsBroadcastK(t *testing.T) {
	skipIfNoMLX(t)

	in := mlx.FromValues([]float32{7}, 1, 1, 1, 1)
	if gatherRingCols(in, 2, 4) != in {
		t.Fatal("broadcast K axis (dim 3 == 1) should return the input unchanged")
	}
}

// TestRotatingApplierDecodeTensorMaskGathers drives a RotatingKVCache
// past the wrap point and then feeds a tensor-backed logical mask
// through its applier at L=1. The applier must materialize the mask
// in logical-position order and gather K columns to the cache's
// ring-slot layout — verified here by comparing against a manual
// gather of the same logical tensor.
func TestRotatingApplierDecodeTensorMaskGathers(t *testing.T) {
	skipIfNoMLX(t)

	const maxSize = 4
	c := NewRotatingKVCache(maxSize)

	// Fill past the wrap point so the ring layout is non-trivial.
	// After 6 single-token writes at positions 0..5 the buffer holds
	// [p4, p5, p2, p3] with c.idx = 2.
	for i := range 6 {
		feedSingle(c, float32(i))
	}

	// Decode step for position 6: write slot 2, c.idx becomes 3.
	b := batchFor(6, 1)
	k, v := singleTokenKV(6)
	history := c.Update(b, k, v)

	// Build a logical-position-space ArrayMask whose cols are
	// [0, 10, 20, 30] — trivial to spot-check post-gather.
	logicalArr := mlx.FromValues([]float32{0, 10, 20, 30}, 1, 1, 1, maxSize)
	logical := nn.ArrayMask(logicalArr)

	got := history.Mask(logical).Array()
	if got == nil {
		t.Fatal("expected composed mask to be an ArrayMask")
	}
	mlx.Eval(got)
	gotFloats := got.Floats()

	// ringIdx=3, K=4: expected gather indices are [(s-3+4)%4] =
	// [1, 2, 3, 0], so the logical row [0,10,20,30] becomes
	// [10, 20, 30, 0] in storage layout.
	want := []float32{10, 20, 30, 0}
	for i := range want {
		if gotFloats[i] != want[i] {
			t.Fatalf("index %d: want %v, got %v", i, want[i], gotFloats[i])
		}
	}
}

// TestRotatingApplierDecodeCausalShortCircuits confirms the existing
// zero/causal fast path still returns an empty AttentionMask so SDPA
// can dispatch to mode="".
func TestRotatingApplierDecodeCausalShortCircuits(t *testing.T) {
	skipIfNoMLX(t)

	const maxSize = 4
	c := NewRotatingKVCache(maxSize)
	for i := range 6 {
		feedSingle(c, float32(i))
	}

	b := batchFor(6, 1)
	k, v := singleTokenKV(6)
	history := c.Update(b, k, v)

	out := history.Mask(nn.CausalMask())
	if !out.IsZero() {
		t.Fatal("causal mask at L=1 should short-circuit to AttentionMask{}")
	}

	out = history.Mask(nn.AttentionMask{})
	if !out.IsZero() {
		t.Fatal("zero mask at L=1 should stay zero")
	}
}

func sameF(a, b float32) bool {
	if math.IsInf(float64(a), -1) && math.IsInf(float64(b), -1) {
		return true
	}
	return a == b
}
