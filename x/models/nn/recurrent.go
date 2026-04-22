package nn

import "github.com/ollama/ollama/x/mlxrunner/mlx"

// RecurrentHistory is an opaque per-forward view a recurrent cache
// hands to the SSM kernel wrappers — prior conv and delta state
// tensors. Nil accessor results mean "no prior state"; the wrappers
// below fall back to zero-initialized state of the shape implied by
// their inputs.
//
// Opaque structure to model code; accessors ConvState/DeltaState
// provide the escape hatch for custom SSM paths.
type RecurrentHistory struct {
	convState, deltaState *mlx.Array
}

// NewRecurrentHistory constructs a RecurrentHistory. Intended for
// cache implementations; callers generally work with one received
// from a cache's Get.
func NewRecurrentHistory(convState, deltaState *mlx.Array) *RecurrentHistory {
	return &RecurrentHistory{convState: convState, deltaState: deltaState}
}

// ConvState returns the current convolution state tensor.
func (h *RecurrentHistory) ConvState() *mlx.Array { return h.convState }

// DeltaState returns the current delta state tensor.
func (h *RecurrentHistory) DeltaState() *mlx.Array { return h.deltaState }

// CausalConv1D runs a depthwise causal 1D convolution with recurrent
// state management. Prepends h's conv state (or zeros, when absent)
// along axis 1, runs the conv, and returns (output, nextConv).
// nextConv is the trailing convTail positions of the concat — write
// it back to the cache via Put alongside the scan's new delta state.
//
// Conv selection: when conv is non-nil (a full nn.Conv1d layer), it
// runs through conv.Forward. Otherwise weight is treated as the bare
// depthwise kernel [C, K] and the fallback manual implementation runs.
// Exactly one of conv or weight should be non-nil.
//
// Shapes: input [B, L, D]; prior state [B, convTail, D]; output
// [B, L, D] (the causal conv strips the prepended state).
//
// Pool-based multi-seq: today h's conv state is a single [B, convTail,
// D] tensor with B == batch rows. When pool mode lands, this wrapper
// will gather from h's pool tensor at the batch's cache indices
// before prepending — callers do not need to change.
func CausalConv1D(input *mlx.Array, conv *Conv1d, weight *mlx.Array, convTail int, h *RecurrentHistory) (out, nextConv *mlx.Array) {
	var prior *mlx.Array
	if h != nil {
		prior = h.ConvState()
	}
	if prior == nil {
		prior = mlx.Zeros(input.DType(), input.Dim(0), convTail, input.Dim(2))
	}
	concat := mlx.Concatenate([]*mlx.Array{prior, input}, 1)
	if conv != nil {
		out = conv.Forward(concat)
	} else {
		out = depthwiseCausalConv1d(concat, weight, int32(input.Dim(1)))
	}
	B := int32(concat.Dim(0))
	total := int32(concat.Dim(1))
	D := int32(concat.Dim(2))
	nextConv = mlx.SliceStartStop(concat,
		[]int32{0, total - int32(convTail), 0},
		[]int32{B, total, D})
	return out, nextConv
}

// depthwiseCausalConv1d implements a depthwise 1D causal convolution
// manually as a sum of kernel-offset multiplies. x has shape
// [B, inLen, C], weight has shape [C, K]; output has shape [B, outLen, C]
// where outLen = inLen - K + 1 (the caller passes outLen to avoid the
// subtraction). Used as the fallback path in CausalConv1D when no
// full Conv1d layer is configured.
func depthwiseCausalConv1d(x, w *mlx.Array, outLen int32) *mlx.Array {
	if x == nil || w == nil {
		return nil
	}
	if w.NumDims() != 2 {
		return nil
	}
	B := int32(x.Dim(0))
	C := int32(w.Dim(0))
	K := int32(w.Dim(1))
	var out *mlx.Array
	for i := range K {
		seg := mlx.SliceStartStop(x, []int32{0, i, 0}, []int32{B, i + outLen, C})
		wi := mlx.SliceStartStop(w, []int32{0, i}, []int32{C, i + 1})
		wi = mlx.Reshape(wi, 1, 1, C)
		term := mlx.Mul(seg, wi)
		if out == nil {
			out = term
		} else {
			out = mlx.Add(out, term)
		}
	}
	return out
}

// GatedDelta wraps mlx.FastGatedDelta with recurrent state management.
// Reads prior delta state from h (or zeros, when absent) and returns
// (output, newDelta). Write newDelta back via the cache's Put
// alongside the conv wrapper's nextConv.
//
// Shape conventions:
//
//	q:     [B, L, numKeyHeads,   headKDim]
//	k:     [B, L, numKeyHeads,   headKDim]
//	v:     [B, L, numValueHeads, headVDim]
//	state: [B, numValueHeads,    headVDim, headKDim]
//
// Pool-based multi-seq: same plan as CausalConv1D — gather prior
// state at the batch's cache indices, scatter new state back on Put,
// callers unchanged.
func GatedDelta(q, k, v, gDecay, beta *mlx.Array, h *RecurrentHistory) (out, newDelta *mlx.Array) {
	var state *mlx.Array
	if h != nil {
		state = h.DeltaState()
	}
	if state == nil {
		state = mlx.Zeros(v.DType(), v.Dim(0), v.Dim(2), v.Dim(3), q.Dim(3))
	}
	return mlx.FastGatedDelta(q, k, v, gDecay, beta, state)
}
