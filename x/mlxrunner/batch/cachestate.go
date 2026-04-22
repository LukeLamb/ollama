package batch

// CacheState is opaque per-forward scratch owned by the nn/cache
// packages. Used to dedup mask-tensor construction and SDPA
// dispatch decisions across layers whose masks end up structurally
// identical during one forward pass. Models never read or write it.
//
// The zero value is a usable empty state; the entries map allocates
// on first Put. When the owning *Batch goes out of scope at end of
// forward, the map becomes unreachable and is GC'd — no explicit
// reset needed.
type CacheState struct {
	entries map[any]any
}

// Get returns the cached value for key and true if present, or nil
// and false otherwise.
func (cs *CacheState) Get(key any) (any, bool) {
	if cs == nil {
		return nil, false
	}
	v, ok := cs.entries[key]
	return v, ok
}

// Put stores value under key, allocating the entries map on first use.
func (cs *CacheState) Put(key, value any) {
	if cs.entries == nil {
		cs.entries = map[any]any{}
	}
	cs.entries[key] = value
}
