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

/// Byte-budgeted, priority-aware LRU cache. `size_of` reports an entry's byte
/// cost; inserts evict until the entry fits, preferring the lowest-priority
/// (and within that, least-recently-used) entry.
///
/// Priority is what makes the expert cache survive a workload whose distinct
/// working set exceeds capacity: routing frequencies span orders of magnitude,
/// so a never-seen-before expert must not displace one that fires every token.
/// With every priority equal this is exactly an LRU.
pub struct LruCache<K: Ord + Clone + std::hash::Hash, V> {
    cap_bytes: usize,
    used_bytes: usize,
    tick: u64,
    entries: HashMap<K, (V, usize, u64, u64)>,
    // (priority, last-used tick, key) - BTreeSet gives O(log n) eviction order
    order: BTreeSet<(u64, u64, K)>,
    size_of: fn(&V) -> usize,
    stats: CacheStats,
    /// keys that eviction must never pick (profile-protected prefix; see the
    /// strata-parity plan P11 phase 1.2). Protection says *eviction* skips
    /// them; it does not restrict what can be inserted.
    protected: std::collections::HashSet<K>,
    /// resident entries whose key is protected (maintained incrementally)
    prot_len: usize,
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
            protected: std::collections::HashSet::new(),
            prot_len: 0,
        }
    }

    /// Look up without touching recency or counting stats (internal use:
    /// re-checks after a slow load must not distort the counters).
    pub fn peek(&self, k: &K) -> Option<&V> {
        self.entries.get(k).map(|(v, _, _, _)| v)
    }

    /// Look up, count a hit/miss, and refresh both recency and priority (the
    /// caller passes the entry's current usage score so a hot entry that has
    /// aged is still not the first to go).
    pub fn get(&mut self, k: &K, prio: u64) -> Option<&V> {
        let Some((old_prio, old_tick)) = self.entries.get(k).map(|e| (e.3, e.2)) else {
            self.stats.misses += 1;
            return None;
        };
        self.tick += 1;
        self.order.remove(&(old_prio, old_tick, k.clone()));
        self.order.insert((prio, self.tick, k.clone()));
        if let Some(e) = self.entries.get_mut(k) {
            e.2 = self.tick;
            e.3 = prio;
        }
        self.stats.hits += 1;
        Some(&self.entries.get(k).unwrap().0)
    }

    /// Would an entry of `size` bytes and this priority survive an insert?
    /// False means the cache is full of strictly hotter entries, so uploading
    /// it would be wasted work - it would be the first thing evicted.
    pub fn admits(&self, size: usize, prio: u64) -> bool {
        if self.used_bytes + size <= self.cap_bytes {
            return true;
        }
        match self.order.iter().next() {
            Some((coldest, _, _)) => prio > *coldest,
            None => true,
        }
    }

    /// Insert, evicting the coldest entries (including a just-inserted one if
    /// it alone exceeds capacity, or if it is colder than everything else and
    /// the cache is full) until it fits. Returns the evicted `(key, value)`
    /// pairs: the key is what the owner must invalidate (the device-side slot
    /// table is indexed by expert id, so an eviction has to clear that entry),
    /// the value is the slab slot it frees.
    pub fn insert(&mut self, k: K, v: V, prio: u64) -> Vec<(K, V)> {
        let mut evicted = Vec::new();
        // drop an existing entry for the key first
        if let Some(old) = self.remove(&k) {
            evicted.push((k.clone(), old));
        }
        let sz = (self.size_of)(&v);
        self.tick += 1;
        if self.protected.contains(&k) {
            self.prot_len += 1;
        }
        self.entries.insert(k.clone(), (v, sz, self.tick, prio));
        self.order.insert((prio, self.tick, k.clone()));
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
        if let Some((v, sz, tick, prio)) = self.entries.remove(k) {
            self.used_bytes -= sz;
            self.order.remove(&(prio, tick, k.clone()));
            if self.protected.contains(k) {
                self.prot_len -= 1;
            }
            return Some(v);
        }
        None
    }

    /// Evict the lowest-priority entry (oldest first within a priority class)
    /// that `keep` accepts.
    fn evict_first<F: Fn(&K) -> bool>(&mut self, keep: F) -> Option<(K, V)> {
        let (prio, t, key) = self.order.iter().find(|(_, _, k)| keep(k)).cloned()?;
        let (v, sz, _, _) = self.entries.remove(&key)?;
        self.used_bytes -= sz;
        self.order.remove(&(prio, t, key.clone()));
        if self.protected.contains(&key) {
            self.prot_len -= 1;
        }
        self.stats.evictions += 1;
        self.stats.evicted_bytes += sz as u64;
        Some((key, v))
    }

    /// Evict the coldest entries from one pool: protected entries when
    /// `want_protected`, otherwise unprotected, skipping `excluded`/`extra`.
    fn evict_pool(
        &mut self,
        n: usize,
        want_protected: bool,
        excluded: &[K],
        extra: &[K],
    ) -> Vec<(K, V)> {
        let mut out = Vec::with_capacity(n.min(self.entries.len()));
        while out.len() < n {
            let victim = self
                .order
                .iter()
                .find(|(_, _, k)| {
                    self.protected.contains(k) == want_protected
                        && !excluded.contains(k)
                        && !extra.contains(k)
                })
                .cloned();
            let Some((prio, t, key)) = victim else { break };
            let Some((v, sz, _, _)) = self.entries.remove(&key) else {
                break;
            };
            self.used_bytes -= sz;
            self.order.remove(&(prio, t, key.clone()));
            if self.protected.contains(&key) {
                self.prot_len -= 1;
            }
            self.stats.evictions += 1;
            self.stats.evicted_bytes += sz as u64;
            out.push((key, v));
        }
        out
    }

    /// Evict the lowest-priority entry, oldest first within a priority class.
    fn evict_lru(&mut self) -> Option<(K, V)> {
        self.evict_first(|_| true)
    }

    /// Recompute every resident entry's priority from `f` (key -> priority),
    /// preserving each entry's recency tick for ties. Resident keys and values
    /// are untouched; only the eviction order changes. Used after the routing
    /// profile shifts so priorities stored at different times are comparable.
    pub fn rescore<F: Fn(&K) -> u64>(&mut self, f: F) {
        let mut order = BTreeSet::new();
        for (k, (_v, _sz, tick, prio)) in self.entries.iter_mut() {
            let p = f(k);
            *prio = p;
            order.insert((p, *tick, k.clone()));
        }
        self.order = order;
    }

    /// Priority of the coldest resident entry whose key is not in `excluded`.
    /// The decode thread uses this to pick a victim that the token in flight did
    /// not select (those ids may be the ones a waiting kernel is about to read).
    pub fn coldest_except(&self, excluded: &[K]) -> Option<u64> {
        self.coldest_except_extra(excluded, &[])
    }

    /// Like `coldest_except`, also excluding `extra` (the prefill wave's experts,
    /// which must stay resident until that wave's kernels have run).
    pub fn coldest_except_extra(&self, excluded: &[K], extra: &[K]) -> Option<u64> {
        self.order
            .iter()
            .find(|(_, _, k)| !excluded.contains(k) && !extra.contains(k))
            .map(|(p, _, _)| *p)
    }

    /// Evict up to `n` coldest entries whose key is not in `excluded`.
    pub fn evict_coldest_except(&mut self, n: usize, excluded: &[K]) -> Vec<(K, V)> {
        self.evict_coldest_except_extra(n, excluded, &[])
    }

    /// Like `evict_coldest_except`, also excluding `extra`.
    pub fn evict_coldest_except_extra(
        &mut self,
        n: usize,
        excluded: &[K],
        extra: &[K],
    ) -> Vec<(K, V)> {
        let mut out = Vec::with_capacity(n.min(self.entries.len()));
        while out.len() < n {
            match self.evict_first(|k| !excluded.contains(k) && !extra.contains(k)) {
                Some(kv) => out.push(kv),
                None => break,
            }
        }
        out
    }

    /// Priority of the coldest resident entry, if any (callers use this to
    /// decide whether a candidate is worth uploading at all).
    pub fn coldest(&self) -> Option<u64> {
        self.order.iter().next().map(|(p, _, _)| *p)
    }

    /// Install the protected key set (recomputing the resident-protected
    /// count). Entries already resident under a protected key count toward
    /// `prot_len` immediately.
    pub fn set_protected(&mut self, ids: impl IntoIterator<Item = K>) {
        self.protected = ids.into_iter().collect();
        self.prot_len = self
            .entries
            .keys()
            .filter(|k| self.protected.contains(k))
            .count();
    }

    /// Drop all protection (explicit cache resize; see `set_slot_capacity`).
    pub fn clear_protection(&mut self) {
        self.protected.clear();
        self.prot_len = 0;
    }

    pub fn is_protected(&self, k: &K) -> bool {
        self.protected.contains(k)
    }

    /// Resident entries whose key is protected.
    pub fn prot_len(&self) -> usize {
        self.prot_len
    }

    /// Priority of the coldest *unprotected* resident entry not in
    /// `excluded`/`extra` - the scratch-pool victim probe.
    pub fn coldest_unprotected_except(&self, excluded: &[K], extra: &[K]) -> Option<u64> {
        self.order
            .iter()
            .find(|(_, _, k)| {
                !self.protected.contains(k) && !excluded.contains(k) && !extra.contains(k)
            })
            .map(|(p, _, _)| *p)
    }

    /// Evict up to `n` coldest unprotected entries, skipping `excluded` and
    /// `extra`.
    pub fn evict_coldest_unprotected(
        &mut self,
        n: usize,
        excluded: &[K],
        extra: &[K],
    ) -> Vec<(K, V)> {
        self.evict_pool(n, false, excluded, extra)
    }

    /// Priority of the coldest *protected* resident entry not in `excluded`.
    pub fn coldest_protected_except(&self, excluded: &[K]) -> Option<u64> {
        self.order
            .iter()
            .find(|(_, _, k)| self.protected.contains(k) && !excluded.contains(k))
            .map(|(p, _, _)| *p)
    }

    /// Evict up to `n` coldest protected entries, skipping `excluded`. Used
    /// when a newly protected expert needs a slot that another (colder)
    /// protected resident holds.
    pub fn evict_coldest_protected(&mut self, n: usize, excluded: &[K]) -> Vec<(K, V)> {
        self.evict_pool(n, true, excluded, &[])
    }

    /// Keys currently resident, for the prefill diff (what must be loaded).
    pub fn keys(&self) -> Vec<K> {
        self.entries.keys().cloned().collect()
    }

    /// Shrink the capacity (e.g. when a session allocation eats the budget),
    /// evicting the coldest entries until the cache fits. Returns them.
    pub fn set_capacity(&mut self, cap_bytes: usize) -> Vec<(K, V)> {
        self.cap_bytes = cap_bytes;
        let mut evicted = Vec::new();
        while self.used_bytes > self.cap_bytes {
            match self.evict_lru() {
                Some(kv) => evicted.push(kv),
                None => break,
            }
        }
        evicted
    }

    /// Evict up to `n` coldest entries regardless of the byte cap, returning
    /// `(key, value)` so the caller knows both what to invalidate and which
    /// slot it just freed.
    pub fn evict_coldest(&mut self, n: usize) -> Vec<(K, V)> {
        let mut out = Vec::with_capacity(n.min(self.entries.len()));
        for _ in 0..n {
            match self.evict_lru() {
                Some(kv) => out.push(kv),
                None => break,
            }
        }
        out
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
        c.insert(1, vec![0; 10], 1);
        c.insert(2, vec![0; 10], 1);
        c.insert(3, vec![0; 10], 1);
        // inserts never count as misses; only get() does
        assert_eq!(c.stats().misses, 0);
        assert_eq!(c.used_bytes(), 30);

        // touch 1 -> 2 becomes LRU (equal priorities, so recency decides)
        assert!(c.get(&1, 1).is_some());
        let ev = c.insert(4, vec![0; 10], 1); // must evict 2
        assert_eq!(ev.len(), 1);
        assert_eq!(ev[0].0, 2, "the evicted key is reported");
        assert!(c.get(&2, 1).is_none());
        assert!(c.get(&1, 1).is_some());
        assert!(c.get(&3, 1).is_some());
        assert!(c.get(&4, 1).is_some());
        let s = c.stats();
        // hits: get(&1) twice + get(&3) + get(&4); miss: get(&2) (evicted)
        assert_eq!(
            (s.hits, s.misses, s.evictions, s.evicted_bytes),
            (4, 1, 1, 10)
        );
    }

    #[test]
    fn hot_entries_survive_a_cold_flood() {
        // three 10-byte slots, four entries wanted: the cold newcomer must be
        // the one that goes, never a hot resident (scan resistance)
        let mut c = LruCache::<u32, Vec<u8>>::new(30, |v| v.len());
        c.insert(1, vec![0; 10], 100);
        c.insert(2, vec![0; 10], 100);
        c.insert(3, vec![0; 10], 100);
        assert!(!c.admits(10, 5), "a colder entry must not be admitted");
        assert!(c.admits(10, 500), "a hotter entry is always admitted");
        // full means full: even one byte must out-rank the coldest resident
        assert!(!c.admits(1, 5));
        assert!(c.admits(1, 101));
        // a cold insert evicts itself, not a hot resident
        let ev = c.insert(4, vec![9; 10], 5);
        assert_eq!(ev, vec![(4, vec![9; 10])]);
        assert!(c.peek(&1).is_some() && c.peek(&2).is_some() && c.peek(&3).is_some());
        assert!(c.peek(&4).is_none());
        // and raising a resident entry's priority protects it
        let mut c = LruCache::<u32, Vec<u8>>::new(30, |v| v.len());
        c.insert(1, vec![0; 10], 1);
        c.insert(2, vec![0; 10], 1);
        c.insert(3, vec![0; 10], 1);
        assert!(c.get(&1, 999).is_some());
        c.insert(4, vec![0; 10], 50);
        assert!(
            c.peek(&1).is_some(),
            "hot entry was evicted by a middling one"
        );
        assert!(c.peek(&2).is_none(), "expected the coldest to go");
    }

    #[test]
    fn oversized_entry_evicts_everything() {
        let mut c = LruCache::<u32, Vec<u8>>::new(10, |v| v.len());
        c.insert(1, vec![0; 5], 1);
        let ev = c.insert(2, vec![0; 25], 1); // alone exceeds cap -> evicted too
        assert_eq!(ev.len(), 2, "both the oversized entry and 1 must come back");
        assert_eq!(c.len(), 0);
        assert!(c.get(&1, 1).is_none());
        assert!(c.get(&2, 1).is_none());
        assert_eq!(c.used_bytes(), 0);
    }

    #[test]
    fn capacity_shrink_evicts() {
        let mut c = LruCache::<u32, Vec<u8>>::new(100, |v| v.len());
        c.insert(1, vec![0; 30], 1);
        c.insert(2, vec![0; 30], 1);
        c.insert(3, vec![0; 30], 1);
        let ev = c.set_capacity(40);
        assert_eq!(ev.len(), 2);
        assert_eq!(c.used_bytes(), 30);
        assert!(c.get(&1, 1).is_none());
        assert!(c.get(&3, 1).is_some());
        assert_eq!(c.stats().evictions, 2);
    }

    #[test]
    fn reinsert_replaces() {
        let mut c = LruCache::<u32, Vec<u8>>::new(100, |v| v.len());
        c.insert(1, vec![0; 30], 1);
        let ev = c.insert(1, vec![0; 20], 7);
        assert_eq!(ev, vec![(1, vec![0; 30])]);
        assert_eq!(c.used_bytes(), 20);
        assert_eq!(c.len(), 1);
        assert_eq!(c.coldest(), Some(7));
        // a replace must not leave the old priority key behind
        assert_eq!(c.order.len(), 1);
    }

    #[test]
    fn keys_reports_resident_set() {
        let mut c = LruCache::<u32, Vec<u8>>::new(100, |v| v.len());
        c.insert(5, vec![0; 10], 3);
        c.insert(9, vec![0; 10], 4);
        let mut k = c.keys();
        k.sort_unstable();
        assert_eq!(k, vec![5, 9]);
        assert_eq!(c.coldest(), Some(3));
    }

    /// When the working set fits in VRAM the eviction policy is irrelevant (the
    /// real model showed 0 evictions over 311 tokens), so the ranked policy has
    /// to earn its keep where it does not fit: a long multi-user session, or a
    /// card whose cache is a fraction of the expert set. This drives the same
    /// skewed routing stream through two caches holding 20% of the experts.
    #[test]
    fn ranked_eviction_beats_recency_when_the_working_set_overflows() {
        const LAYERS: u32 = 4;
        const NEXP: u32 = 256;
        const TOKENS: u32 = 600;
        const TOPK: u32 = 8;
        const BLOB: usize = 10;
        // 20% of the expert set fits
        let cap = (LAYERS as usize * NEXP as usize * BLOB) / 5;
        let mut lru = LruCache::<u32, u8>::new(cap, |_| BLOB);
        let mut ranked = LruCache::<u32, u8>::new(cap, |_| BLOB);
        let mut counts = vec![0u32; (LAYERS * NEXP) as usize];

        let mut state = 0x2545F4914F6CDD1Du64;
        let mut rand = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 40) as f64) / ((1u64 << 24) as f64)
        };

        let mut lru_hits = 0u64;
        let mut ranked_hits = 0u64;
        for _ in 0..TOKENS {
            for l in 0..LAYERS {
                for _ in 0..TOPK {
                    // cube of a uniform draw: heavily skewed to low ids, like
                    // real routing where a few experts per layer carry most
                    // tokens, with a long tail that must not evict them
                    let r = rand();
                    let e = (((r * r * r) * NEXP as f64) as u32).min(NEXP - 1);
                    let key = l * NEXP + e;
                    counts[key as usize] += 1;
                    let prio = (counts[key as usize] / 8) as u64;
                    if lru.get(&key, 0).is_none() {
                        let _ = lru.insert(key, 0, 0);
                    } else {
                        lru_hits += 1;
                    }
                    if ranked.get(&key, prio).is_none() {
                        let _ = ranked.insert(key, 0, prio);
                    } else {
                        ranked_hits += 1;
                    }
                }
            }
        }
        let lookups = u64::from(TOKENS * LAYERS * TOPK);
        let total = lookups as f64;
        eprintln!(
            "overflow policy ({} lookups, cache holds 20% of {} experts): LRU {:.3} vs ranked {:.3} hit rate",
            lookups,
            LAYERS * NEXP,
            lru_hits as f64 / total,
            ranked_hits as f64 / total
        );
        assert!(
            ranked_hits > lru_hits + lookups / 20,
            "ranked {} must beat LRU {} by a clear margin",
            ranked_hits,
            lru_hits
        );
        // and both must stay inside the byte budget
        assert!(lru.used_bytes() <= cap && ranked.used_bytes() <= cap);
    }

    #[test]
    fn evicted_values_are_returned_for_recycling() {
        let mut c = LruCache::<u32, Vec<u8>>::new(30, |v| v.len());
        assert!(c.insert(1, vec![7; 10], 1).is_empty());
        assert!(c.insert(2, vec![8; 10], 1).is_empty());
        assert!(c.insert(3, vec![9; 10], 1).is_empty());
        // inserting a 4th must evict key 1 (LRU) and hand the value back
        let out = c.insert(4, vec![0; 10], 1);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0], (1, vec![7; 10]));
        // replacing a live key hands back the old value
        let out = c.insert(2, vec![42; 5], 1);
        assert_eq!(out, vec![(2, vec![8; 10])]);
        // shrinking hands back everything it evicts
        let mut c = LruCache::<u32, Vec<u8>>::new(200, |v| v.len());
        c.insert(1, vec![1; 50], 1);
        c.insert(2, vec![2; 50], 1);
        c.insert(3, vec![3; 50], 1);
        c.insert(4, vec![4; 50], 1);
        let mut out = c.set_capacity(100);
        out.sort_by_key(|kv| kv.0);
        assert_eq!(out, vec![(1, vec![1; 50]), (2, vec![2; 50])]);
        assert_eq!(c.used_bytes(), 100);
    }

    #[test]
    fn rescore_changes_eviction_order_without_touching_residents() {
        let mut c = LruCache::<u32, Vec<u8>>::new(30, |v| v.len());
        c.insert(1, vec![1; 10], 10);
        c.insert(2, vec![2; 10], 8);
        c.insert(3, vec![3; 10], 6);
        assert_eq!(c.coldest(), Some(6));
        assert_eq!(c.coldest_except(&[3]), Some(8));
        // key 1 has gone cold and key 3 is now the hottest
        c.rescore(|&k| match k {
            1 => 1,
            2 => 5,
            _ => 9,
        });
        assert_eq!(c.coldest(), Some(1));
        assert_eq!(c.coldest_except(&[1]), Some(5));
        assert_eq!(c.len(), 3);
        assert_eq!(c.used_bytes(), 30);
        let ev = c.evict_coldest(1);
        assert_eq!(ev, vec![(1, vec![1; 10])]);
        // a hit after rescore updates the new key's priority
        assert!(c.get(&2, 7).is_some());
        assert_eq!(c.coldest_except(&[2]), Some(9));
    }

    #[test]
    fn pinned_keys_are_skipped_by_eviction() {
        let mut c = LruCache::<u32, Vec<u8>>::new(30, |v| v.len());
        c.insert(1, vec![0; 10], 1);
        c.insert(2, vec![0; 10], 2);
        c.insert(3, vec![0; 10], 3);
        // the two coldest are pinned: only 3 is a legal victim
        assert_eq!(c.coldest_except(&[1, 2]), Some(3));
        assert_eq!(c.coldest_except(&[1, 2, 3]), None);
        let ev = c.evict_coldest_except(1, &[1, 2]);
        assert_eq!(ev.len(), 1);
        assert_eq!(ev[0].0, 3);
        // nothing left to evict without touching a pinned key
        assert!(c.evict_coldest_except(1, &[1, 2]).is_empty());
        assert!(c.peek(&1).is_some() && c.peek(&2).is_some());
        assert_eq!(c.len(), 2);
    }

    #[test]
    fn evict_coldest_frees_room_beyond_the_cap() {
        // the cache is exactly full and a new upload needs device bytes: the
        // out-of-memory path evicts regardless of the byte accounting
        let mut c = LruCache::<u32, Vec<u8>>::new(30, |v| v.len());
        c.insert(1, vec![1; 10], 5);
        c.insert(2, vec![2; 10], 4);
        c.insert(3, vec![3; 10], 9);
        // coldest priority first (key 2), then key 1; the hot key 3 survives
        let out = c.evict_coldest(2);
        assert_eq!(out, vec![(2, vec![2; 10]), (1, vec![1; 10])]);
        assert_eq!(c.used_bytes(), 10);
        assert!(c.peek(&3).is_some());
        // asking for more than exists is not an error
        assert_eq!(c.evict_coldest(8).len(), 1);
        assert!(c.evict_coldest(4).is_empty());
        assert_eq!(c.used_bytes(), 0);
    }

    #[test]
    fn protected_entries_survive_a_scratch_flood() {
        // partition: keys 1..3 protected, the cache keeps getting hammered by
        // cold newcomers that may only evict unprotected entries
        let mut c = LruCache::<u32, Vec<u8>>::new(30, |v| v.len());
        c.insert(1, vec![0; 10], 90);
        c.insert(2, vec![0; 10], 80);
        c.insert(3, vec![0; 10], 70);
        c.set_protected([1, 2, 3]);
        assert_eq!(c.prot_len(), 3);
        // unprotected pool is empty: a cold flood evicts nothing
        let ev = c.evict_coldest_unprotected(2, &[0; 0], &[0; 0]);
        assert!(ev.is_empty(), "protected entries must never be victims");
        assert_eq!(c.len(), 3);
        assert_eq!(c.coldest_unprotected_except(&[], &[]), None);
        // a new unprotected insert is its own victim (all residents protected)
        let ev = c.insert(4, vec![9; 10], 5);
        assert_eq!(ev.len(), 1);
        assert_eq!(ev[0].0, 4);
        assert!(c.peek(&1).is_some() && c.peek(&2).is_some() && c.peek(&3).is_some());
        // once one scratch entry lives, *it* is the eviction target
        c.insert(5, vec![0; 10], 60); // evicts itself? cap 30: 3 protected + 1 = 40 > 30
                                      // the cap forces an eviction; protected are skipped, so either 5 goes
                                      // or ... with equal recency the only unprotected candidate is 5 itself
        assert!(c.peek(&5).is_none());
        let ev = c.insert(6, vec![0; 10], 65);
        // 6 outranks nothing unprotected; cache is 3 protected + possibly 6
        // self-evicted. The invariant that matters: 1..3 stay.
        assert_eq!(ev.iter().filter(|(k, _)| *k <= 3).count(), 0);
        assert!(c.peek(&1).is_some() && c.peek(&2).is_some() && c.peek(&3).is_some());
    }

    #[test]
    fn protected_pool_evicts_within_the_pool_only() {
        let mut c = LruCache::<u32, Vec<u8>>::new(40, |v| v.len());
        c.insert(1, vec![0; 10], 10);
        c.insert(2, vec![0; 10], 20);
        c.set_protected([1, 2]);
        c.insert(3, vec![0; 10], 5); // unprotected
        c.insert(4, vec![0; 10], 6); // unprotected, fits (4 slots x 10 = 40)
        assert_eq!(c.prot_len(), 2);
        // a hotter protected newcomer displaces the coldest protected only
        let ev = c.evict_coldest_protected(1, &[0; 0]);
        assert_eq!(ev.len(), 1);
        assert_eq!(ev[0].0, 1, "key 1 is the coldest protected");
        assert_eq!(c.prot_len(), 1);
        assert!(c.peek(&3).is_some() && c.peek(&4).is_some());
        // unprotected eviction never touches the remaining protected entry
        let ev = c.evict_coldest_unprotected(3, &[0; 0], &[0; 0]);
        assert_eq!(ev.iter().map(|(k, _)| *k).collect::<Vec<_>>(), vec![3, 4]);
        assert!(c.peek(&2).is_some());
        // clear_protection restores plain LRU behaviour
        c.clear_protection();
        assert_eq!(c.prot_len(), 0);
        let ev = c.evict_coldest(1);
        assert_eq!(ev[0].0, 2);
    }

    #[test]
    fn prot_len_tracks_residency_across_insert_and_remove() {
        let mut c = LruCache::<u32, Vec<u8>>::new(100, |v| v.len());
        c.set_protected([1, 2, 3]);
        assert_eq!(c.prot_len(), 0);
        c.insert(1, vec![0; 10], 5);
        assert_eq!(c.prot_len(), 1);
        c.insert(4, vec![0; 10], 5); // unprotected
        assert_eq!(c.prot_len(), 1);
        // replacing a protected key keeps the count at 1
        c.insert(1, vec![1; 10], 7);
        assert_eq!(c.prot_len(), 1);
        c.evict_coldest(2); // evicts by priority: 4(5) then 1(7)
        assert_eq!(c.prot_len(), 0);
    }
}
