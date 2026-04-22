package batch

import (
	"github.com/ollama/ollama/x/mlxrunner/mlx"
)

// Batch is the per-forward-pass input handed to a model.
type Batch struct {
	// InputIDs is the input token IDs for this forward pass, shape (B, L).
	InputIDs *mlx.Array

	// SeqOffsets gives each row's current position within its sequence —
	// where the chunk in InputIDs starts. Length equals the batch dimension
	// of InputIDs.
	SeqOffsets []int32

	// SeqQueryLens is each row's real query length in this forward. Values
	// less than L mean the row's tail is padding that the cache must mask
	// out. Length equals the batch dimension of InputIDs. With B = 1 this
	// is always []int32{L}.
	SeqQueryLens []int32

	// CacheState is opaque per-forward scratch owned by the cache package.
	// The zero value is a usable empty state — runner code does not need
	// to initialize it. Models never read it.
	CacheState CacheState
}
