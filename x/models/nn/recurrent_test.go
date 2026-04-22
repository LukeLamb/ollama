package nn

import (
	"testing"

	"github.com/ollama/ollama/x/mlxrunner/mlx"
)

func ones(dtype mlx.DType, shape ...int) *mlx.Array {
	return mlx.AddScalar(mlx.Zeros(dtype, shape...), 1)
}

func TestCausalConv1DZeroFallback(t *testing.T) {
	skipIfNoMLX(t)
	B, L, D, convTail, K := 1, 4, 3, 2, 3
	input := ones(mlx.DTypeFloat32, B, L, D)
	// Weight shape is [C, K]; with K = convTail+1 and weights all 1,
	// each output position is the sum of convTail+1 input positions.
	weight := ones(mlx.DTypeFloat32, D, K)

	out, nextConv := CausalConv1D(input, nil, weight, convTail, nil)
	mlx.Eval(out, nextConv)

	if dims := out.Dims(); len(dims) != 3 || dims[0] != B || dims[1] != L || dims[2] != D {
		t.Fatalf("out dims = %v, want [%d %d %d]", dims, B, L, D)
	}
	if dims := nextConv.Dims(); len(dims) != 3 || dims[0] != B || dims[1] != convTail || dims[2] != D {
		t.Fatalf("nextConv dims = %v, want [%d %d %d]", dims, B, convTail, D)
	}
	// With zeros prior prepended and all-ones weights, each output
	// position sums min(position+1, K) ones from the prepended state
	// and trailing input. Just verify the last position saw a full
	// kernel window (sum == K).
	got := out.Floats()
	last := got[(L-1)*D]
	if last != float32(K) {
		t.Fatalf("out[B=0, L=%d, D=0] = %v, want %d (full window sum)", L-1, last, K)
	}
	// nextConv is the trailing convTail of the concat — the input's
	// own tail ones, not the zero prior.
	tail := nextConv.Floats()
	for i, v := range tail {
		if v != 1 {
			t.Fatalf("nextConv[%d] = %v, want 1", i, v)
		}
	}
}

func TestCausalConv1DUsesPriorState(t *testing.T) {
	skipIfNoMLX(t)
	B, L, D, convTail, K := 1, 2, 3, 2, 3
	input := ones(mlx.DTypeFloat32, B, L, D)
	priorVals := []float32{
		7, 7, 7,
		8, 8, 8,
	}
	prior := mlx.FromValues(priorVals, B, convTail, D)
	h := NewRecurrentHistory(prior, nil)
	weight := ones(mlx.DTypeFloat32, D, K)

	out, nextConv := CausalConv1D(input, nil, weight, convTail, h)
	mlx.Eval(out, nextConv)

	if dims := out.Dims(); dims[1] != L {
		t.Fatalf("out seq len = %d, want %d", dims[1], L)
	}
	// First output position sees [prior[0], prior[1], input[0]] = 7+8+1 = 16.
	got := out.Floats()
	if first := got[0]; first != 16 {
		t.Fatalf("out[0] = %v, want 16 (7+8+1 with all-ones weight)", first)
	}
	// nextConv is the trailing convTail positions of concat — the
	// input's ones, not the prior.
	tail := nextConv.Floats()
	for i, v := range tail {
		if v != 1 {
			t.Fatalf("nextConv[%d] = %v, want 1", i, v)
		}
	}
}

func TestGatedDeltaZeroFallback(t *testing.T) {
	skipIfNoMLX(t)
	B, L, nK, nV, dK, dV := 1, 2, 1, 1, 4, 4
	q := ones(mlx.DTypeFloat32, B, L, nK, dK)
	k := ones(mlx.DTypeFloat32, B, L, nK, dK)
	v := ones(mlx.DTypeFloat32, B, L, nV, dV)
	gDecay := ones(mlx.DTypeFloat32, B, L, nV)
	beta := ones(mlx.DTypeFloat32, B, L, nV)

	outA, stateA := GatedDelta(q, k, v, gDecay, beta, nil)
	zero := mlx.Zeros(mlx.DTypeFloat32, B, nV, dV, dK)
	outB, stateB := mlx.FastGatedDelta(q, k, v, gDecay, beta, zero)
	mlx.Eval(outA, stateA, outB, stateB)

	gotOut, wantOut := outA.Floats(), outB.Floats()
	for i := range wantOut {
		if gotOut[i] != wantOut[i] {
			t.Fatalf("output[%d]: wrapper=%v direct=%v", i, gotOut[i], wantOut[i])
		}
	}
	gotState, wantState := stateA.Floats(), stateB.Floats()
	for i := range wantState {
		if gotState[i] != wantState[i] {
			t.Fatalf("state[%d]: wrapper=%v direct=%v", i, gotState[i], wantState[i])
		}
	}
}

func TestGatedDeltaUsesPriorState(t *testing.T) {
	skipIfNoMLX(t)
	B, L, nK, nV, dK, dV := 1, 2, 1, 1, 4, 4
	q := ones(mlx.DTypeFloat32, B, L, nK, dK)
	k := ones(mlx.DTypeFloat32, B, L, nK, dK)
	v := ones(mlx.DTypeFloat32, B, L, nV, dV)
	gDecay := ones(mlx.DTypeFloat32, B, L, nV)
	beta := ones(mlx.DTypeFloat32, B, L, nV)

	priorState := mlx.MulScalar(ones(mlx.DTypeFloat32, B, nV, dV, dK), 3)
	h := NewRecurrentHistory(nil, priorState)

	outA, _ := GatedDelta(q, k, v, gDecay, beta, h)
	outB, _ := mlx.FastGatedDelta(q, k, v, gDecay, beta, priorState)
	mlx.Eval(outA, outB)

	gotOut, wantOut := outA.Floats(), outB.Floats()
	for i := range wantOut {
		if gotOut[i] != wantOut[i] {
			t.Fatalf("output[%d]: wrapper=%v direct=%v", i, gotOut[i], wantOut[i])
		}
	}
}
