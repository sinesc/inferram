//! VRAM expert cache bookkeeping - pure host-side LRU logic, no CUDA types.
//! The GPU side (weights.rs) stores `DeviceBuffer<u8>` triples as values;
//! this module only tracks keys, sizes, capacity and hit/miss/eviction
//! counters so it is unit-testable without a device.

use std::collections::{BTreeSet, HashMap};

#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
pub struct CacheStats {
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub evicted_bytes: u64,
}

/// Byte-budgeted LRU cache. `size_of` reports an entry's byte cost; inserts
/// evict least-recently-used entries until the entry fits.
pub struct LruCache<K: Ord + Clone + std::hash::Hash, V> {
    cap_bytes: usize,
    used_bytes: usize,
    tick: u64,
    entries: HashMap<K, (V, usize, u64)>,
    // (last-used tick, key) - BTreeSet gives O(log n) recency order
    order: BTreeSet<(u64, K)>,
    size_of: fn(&V) -> usize,
    stats: CacheStats,
}

impl<K: Ord + Clone + std::hash::Hash, V> LruCache<K, V> {
    pub fn new(cap_bytes: usize, size_of: fn(&V) -> usize) -> Self {
        LruCache {
            cap_bytes,
            used_bytes: 0,
            tick: 0,
            entries: HashMap::new(),
            order: BTreeSet::new(),
            size_of,
            stats: CacheStats::default(),
        }
    }

    /// Look up without touching recency or counting stats (internal use:
    /// re-checks after a slow load must not distort the counters).
    pub fn peek(&self, k: &K) -> Option<&V> {
        self.entries.get(k).map(|(v, _, _)| v)
    }

    pub fn get(&mut self, k: &K) -> Option<&V> {
        match self.entries.get(k) {
            Some((_, _, tick)) => {
                let tick = *tick;
                self.tick += 1;
                // move to most-recent
                self.order.remove(&(tick, k.clone()));
                self.order.insert((self.tick, k.clone()));
                if let Some((_, _, t)) = self.entries.get_mut(k) {
                    *t = self.tick;
                }
                self.stats.hits += 1;
                Some(&self.entries.get(k).unwrap().0)
            }
            None => {
                self.stats.misses += 1;
                None
            }
        }
    }

    /// Insert, evicting LRU entries (including a just-inserted one if it
    /// alone exceeds capacity) until it fits. Returns the evicted values so
    /// the owner can recycle (or explicitly release) them instead of letting
    /// them drop unseen.
    pub fn insert(&mut self, k: K, v: V) -> Vec<V> {
        let mut evicted = Vec::new();
        // drop an existing entry for the key first
        if let Some(old) = self.remove(&k) {
            evicted.push(old);
        }
        let sz = (self.size_of)(&v);
        self.tick += 1;
        self.entries.insert(k.clone(), (v, sz, self.tick));
        self.order.insert((self.tick, k.clone()));
        self.used_bytes += sz;
        while self.used_bytes > self.cap_bytes {
            match self.evict_lru() {
                Some(v) => evicted.push(v),
                None => break,
            }
        }
        evicted
    }

    fn remove(&mut self, k: &K) -> Option<V> {
        if let Some((v, sz, tick)) = self.entries.remove(k) {
            self.used_bytes -= sz;
            self.order.remove(&(tick, k.clone()));
            return Some(v);
        }
        None
    }

    fn evict_lru(&mut self) -> Option<V> {
        let (t, key) = self.order.iter().next().cloned()?;
        if let Some((v, sz, _)) = self.entries.remove(&key) {
            self.used_bytes -= sz;
            self.order.remove(&(t, key.clone()));
            self.stats.evictions += 1;
            self.stats.evicted_bytes += sz as u64;
            return Some(v);
        }
        None
    }

    /// Shrink the capacity (e.g. when a session allocation eats the budget),
    /// evicting LRU entries until the cache fits. Returns the evicted values.
    pub fn set_capacity(&mut self, cap_bytes: usize) -> Vec<V> {
        self.cap_bytes = cap_bytes;
        let mut evicted = Vec::new();
        while self.used_bytes > self.cap_bytes {
            match self.evict_lru() {
                Some(v) => evicted.push(v),
                None => break,
            }
        }
        evicted
    }

    pub fn used_bytes(&self) -> usize {
        self.used_bytes
    }
    pub fn cap_bytes(&self) -> usize {
        self.cap_bytes
    }
    pub fn len(&self) -> usize {
        self.entries.len()
    }
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
    pub fn stats(&self) -> CacheStats {
        self.stats
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hit_miss_and_eviction_order() {
        let mut c = LruCache::<u32, Vec<u8>>::new(30, |v| v.len());
        c.insert(1, vec![0; 10]);
        c.insert(2, vec![0; 10]);
        c.insert(3, vec![0; 10]);
        // inserts never count as misses; only get() does
        assert_eq!(c.stats().misses, 0);
        assert_eq!(c.used_bytes(), 30);

        // touch 1 -> 2 becomes LRU
        assert!(c.get(&1).is_some());
        c.insert(4, vec![0; 10]); // must evict 2
        assert!(c.get(&2).is_none());
        assert!(c.get(&1).is_some());
        assert!(c.get(&3).is_some());
        assert!(c.get(&4).is_some());
        let s = c.stats();
        // hits: get(&1) twice + get(&3) + get(&4); miss: get(&2) (evicted)
        assert_eq!(
            (s.hits, s.misses, s.evictions, s.evicted_bytes),
            (4, 1, 1, 10)
        );
    }

    #[test]
    fn oversized_entry_evicts_everything() {
        let mut c = LruCache::<u32, Vec<u8>>::new(10, |v| v.len());
        c.insert(1, vec![0; 5]);
        c.insert(2, vec![0; 25]); // alone exceeds cap -> evicted too
        assert_eq!(c.len(), 0);
        assert!(c.get(&1).is_none());
        assert!(c.get(&2).is_none());
        assert_eq!(c.used_bytes(), 0);
    }

    #[test]
    fn capacity_shrink_evicts() {
        let mut c = LruCache::<u32, Vec<u8>>::new(100, |v| v.len());
        c.insert(1, vec![0; 30]);
        c.insert(2, vec![0; 30]);
        c.insert(3, vec![0; 30]);
        c.set_capacity(40);
        assert_eq!(c.used_bytes(), 30);
        assert!(c.get(&1).is_none());
        assert!(c.get(&3).is_some());
        assert_eq!(c.stats().evictions, 2);
    }

    #[test]
    fn reinsert_replaces() {
        let mut c = LruCache::<u32, Vec<u8>>::new(100, |v| v.len());
        c.insert(1, vec![0; 30]);
        c.insert(1, vec![0; 20]);
        assert_eq!(c.used_bytes(), 20);
        assert_eq!(c.len(), 1);
    }

    #[test]
    fn evicted_values_are_returned_for_recycling() {
        let mut c = LruCache::<u32, Vec<u8>>::new(30, |v| v.len());
        assert!(c.insert(1, vec![7; 10]).is_empty());
        assert!(c.insert(2, vec![8; 10]).is_empty());
        assert!(c.insert(3, vec![9; 10]).is_empty());
        // inserting a 4th must evict key 1 (LRU) and hand the value back
        let out = c.insert(4, vec![0; 10]);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0], vec![7; 10]);
        // replacing a live key hands back the old value
        let out = c.insert(2, vec![42; 5]);
        assert_eq!(out, vec![vec![8; 10]]);
        // shrinking hands back everything it evicts
        let mut c = LruCache::<u32, Vec<u8>>::new(200, |v| v.len());
        c.insert(1, vec![1; 50]);
        c.insert(2, vec![2; 50]);
        c.insert(3, vec![3; 50]);
        c.insert(4, vec![4; 50]);
        let mut out = c.set_capacity(100);
        out.sort_by_key(|v| v[0]);
        assert_eq!(out, vec![vec![1; 50], vec![2; 50]]);
        assert_eq!(c.used_bytes(), 100);
    }
}
