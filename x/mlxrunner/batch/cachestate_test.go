package batch

import (
	"testing"

	"github.com/ollama/ollama/x/mlxrunner/mlx"
)

func skipIfNoMLX(t *testing.T) {
	t.Helper()
	if err := mlx.CheckInit(); err != nil {
		t.Skipf("MLX not available: %v", err)
	}
}

func TestCacheStateZeroGet(t *testing.T) {
	var cs CacheState
	if _, ok := cs.Get("missing"); ok {
		t.Fatal("zero CacheState should miss on any key")
	}
}

func TestCacheStatePutGet(t *testing.T) {
	skipIfNoMLX(t)
	var cs CacheState
	tensor := mlx.Zeros(mlx.DTypeFloat32, 1, 1)
	cs.Put("k", tensor)
	got, ok := cs.Get("k")
	if !ok {
		t.Fatal("expected hit after Put")
	}
	if got != tensor {
		t.Fatal("stored tensor should round-trip")
	}
}

func TestCacheStateMultipleKeys(t *testing.T) {
	skipIfNoMLX(t)
	var cs CacheState
	t1 := mlx.Zeros(mlx.DTypeFloat32, 1, 1)
	t2 := mlx.Zeros(mlx.DTypeFloat32, 2, 2)
	cs.Put(1, t1)
	cs.Put(2, t2)
	if got, ok := cs.Get(1); !ok || got != t1 {
		t.Fatal("key 1 missing or wrong")
	}
	if got, ok := cs.Get(2); !ok || got != t2 {
		t.Fatal("key 2 missing or wrong")
	}
	if _, ok := cs.Get(3); ok {
		t.Fatal("unset key should miss")
	}
}

func TestCacheStateZeroLazyInit(t *testing.T) {
	skipIfNoMLX(t)
	// Two independent CacheState values don't share storage.
	var a, b CacheState
	tensor := mlx.Zeros(mlx.DTypeFloat32, 1, 1)
	a.Put("k", tensor)
	if _, ok := b.Get("k"); ok {
		t.Fatal("distinct CacheStates must not share storage")
	}
}
