// SPDX-License-Identifier: MIT OR Apache-2.0

/// Cache hit/miss counters reported by codec contexts.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CacheStats {
    /// Number of cache lookups that reused existing state.
    pub hits: u64,
    /// Number of cache lookups that had to build new state.
    pub misses: u64,
    /// Number of currently occupied cache slots.
    pub occupied_slots: u64,
    /// Number of cache entries evicted by later insertions.
    pub evictions: u64,
}

impl CacheStats {}
