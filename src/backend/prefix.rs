//! Conversation-local prefix cache state shared by the CPU and NVIDIA sessions.
//!
//! The model state that can be rewound by position alone (KV cache, QSA
//! indexer keys/blocks) is not stored here. A snapshot contains only the
//! recurrent state that cannot be derived from a position: GDN state/conv
//! history for every recurrent layer plus PLE conv history. `ple_toks` is
//! rebuilt from `history` when a checkpoint is restored.

use crate::arch::Arch;

/// Tokens between automatic rolling checkpoints.
pub const PREFIX_CHECKPOINT_STRIDE: usize = 512;
/// Prompt-boundary checkpoints kept (one per recent prompt prefill).
pub const PREFIX_PROMPT_SLOTS: usize = 4;
/// Rolling checkpoints kept (most recent positions).
pub const PREFIX_ROLLING_SLOTS: usize = 8;

/// Number of f32 values in one recurrent/PLE state snapshot.
///
/// Layout, identical on CPU and NVIDIA:
///   for each recurrent layer in ascending layer order:
///       ssm state [ssm_state_elems], then conv [(ssm_conv_kernel - 1) * ssm_conv_channels]
///   then ple_hist [(ple_conv_kernel - 1) * ple_ngram * hc_dim] (0 without PLE)
pub fn state_elems(a: &Arch) -> usize {
    let conv = (a.ssm_conv_kernel - 1) * a.ssm_conv_channels;
    let n_rec = a.recurrent.iter().filter(|&&r| r).count();
    let ple = if a.ple_layers.is_empty() {
        0
    } else {
        (a.ple_conv_kernel - 1) * a.ple_ngram * a.hc_dim
    };
    n_rec * (a.ssm_state_elems + conv) + ple
}

pub fn common_prefix_len(history: &[u32], prompt: &[u32]) -> usize {
    history
        .iter()
        .zip(prompt)
        .take_while(|(a, b)| a == b)
        .count()
}

#[derive(Clone, Default)]
pub struct PrefixStats {
    pub requests: u64,
    pub prompt_tokens: u64,
    pub reused_tokens: u64,
    pub replayed_tokens: u64,
    pub saved_prompt: u64,
    pub saved_rolling: u64,
    pub restored: u64,
    pub fallback_resets: u64,
}

pub struct SnapshotSlot {
    pub pos: usize,
    pub used: bool,
    pub data: Vec<f32>,
}

pub enum Action {
    AlreadyAt {
        target: usize,
    },
    Restore {
        target: usize,
        slot: usize,
        ckpt_pos: usize,
        replay: Vec<u32>,
    },
    Reset,
}

pub struct PrefixCache {
    pub history: Vec<u32>,
    pub slots: Vec<SnapshotSlot>,
    prompt_ring: Vec<usize>,
    rolling_ring: Vec<usize>,
    last_rolling_pos: usize,
    pub stats: PrefixStats,
}

impl PrefixCache {
    /// Allocate all checkpoint slots up front (host RAM only). Returns None if
    /// the allocation cannot be reserved.
    pub fn new(state_elems: usize) -> Option<Self> {
        let total = PREFIX_PROMPT_SLOTS + PREFIX_ROLLING_SLOTS;
        let mut slots = Vec::new();
        slots.try_reserve_exact(total).ok()?;
        for _ in 0..total {
            let mut data: Vec<f32> = Vec::new();
            data.try_reserve_exact(state_elems).ok()?;
            data.resize(state_elems, 0.0);
            slots.push(SnapshotSlot {
                pos: 0,
                used: false,
                data,
            });
        }
        let mut history = Vec::new();
        let _ = history.try_reserve(4096);
        Some(PrefixCache {
            history,
            slots,
            prompt_ring: Vec::with_capacity(PREFIX_PROMPT_SLOTS),
            rolling_ring: Vec::with_capacity(PREFIX_ROLLING_SLOTS),
            last_rolling_pos: 0,
            stats: PrefixStats::default(),
        })
    }

    pub fn record_tokens(&mut self, tokens: &[u32]) {
        self.history.extend_from_slice(tokens);
    }

    pub fn due_rolling(&self, pos: usize) -> bool {
        pos >= self.last_rolling_pos + PREFIX_CHECKPOINT_STRIDE
    }

    /// Reserve a slot in the prompt or rolling ring (evicting the oldest slot of
    /// that ring when full). The slot is marked used only by `commit`.
    pub fn reserve(&mut self, prompt: bool, pos: usize) -> usize {
        let (base, cap, ring) = if prompt {
            (0, PREFIX_PROMPT_SLOTS, &mut self.prompt_ring)
        } else {
            (
                PREFIX_PROMPT_SLOTS,
                PREFIX_ROLLING_SLOTS,
                &mut self.rolling_ring,
            )
        };
        let idx = if ring.len() < cap {
            let i = base + ring.len();
            ring.push(i);
            i
        } else {
            let i = ring.remove(0);
            ring.push(i);
            i
        };
        let slot = &mut self.slots[idx];
        slot.pos = pos;
        slot.used = false;
        idx
    }

    pub fn slot_data_mut(&mut self, idx: usize) -> &mut [f32] {
        &mut self.slots[idx].data
    }

    pub fn commit(&mut self, idx: usize, pos: usize, prompt: bool) {
        self.slots[idx].pos = pos;
        self.slots[idx].used = true;
        if prompt {
            self.stats.saved_prompt += 1;
        } else {
            self.last_rolling_pos = self.last_rolling_pos.max(pos);
            self.stats.saved_rolling += 1;
        }
    }

    /// Largest used checkpoint position <= target; ties prefer a prompt slot.
    pub fn best_le(&self, target: usize) -> Option<(usize, usize)> {
        let mut best: Option<(usize, usize, bool)> = None;
        for (i, slot) in self.slots.iter().enumerate() {
            if !slot.used || slot.pos > target {
                continue;
            }
            let is_prompt = i < PREFIX_PROMPT_SLOTS;
            let better = match best {
                None => true,
                Some((_, pos, best_prompt)) => {
                    slot.pos > pos || (slot.pos == pos && is_prompt && !best_prompt)
                }
            };
            if better {
                best = Some((i, slot.pos, is_prompt));
            }
        }
        best.map(|(i, pos, _)| (i, pos))
    }

    pub fn rewind_history(&mut self, new_len: usize) {
        self.history.truncate(new_len);
    }

    pub fn restore_meta(&mut self, ckpt_pos: usize) {
        self.rewind_history(ckpt_pos);
        self.stats.restored += 1;
    }

    /// Clear conversation-specific state while keeping the allocation/config
    /// and cumulative stats.
    pub fn clear_metadata(&mut self) {
        self.history.clear();
        self.prompt_ring.clear();
        self.rolling_ring.clear();
        self.last_rolling_pos = 0;
        for s in self.slots.iter_mut() {
            s.used = false;
            s.pos = 0;
        }
    }

    pub fn stats_line(&self) -> String {
        let reused = self.stats.reused_tokens;
        let prompt_tokens = self.stats.prompt_tokens.max(1);
        let pct = 100.0 * reused as f64 / prompt_tokens as f64;
        let prompt_ck = self.slots[..PREFIX_PROMPT_SLOTS]
            .iter()
            .filter(|s| s.used)
            .count();
        let rolling_ck = self.slots[PREFIX_PROMPT_SLOTS..]
            .iter()
            .filter(|s| s.used)
            .count();
        format!(
            "prefix: reused {} / {} prompt tokens ({:.1}%) | replayed {} | checkpoints {} prompt / {} rolling | restores {} | fallbacks {}",
            reused,
            self.stats.prompt_tokens,
            pct,
            self.stats.replayed_tokens,
            prompt_ck,
            rolling_ck,
            self.stats.restored,
            self.stats.fallback_resets
        )
    }
}

/// Decide what `reuse_prefix` should do for `prompt`. `session_pos` is the
/// current session position (equals history length on a consistent session).
pub fn plan(cache: &mut PrefixCache, prompt: &[u32], session_pos: usize) -> Action {
    cache.stats.requests += 1;
    cache.stats.prompt_tokens += prompt.len() as u64;
    let lcp = common_prefix_len(&cache.history, prompt);
    // Leave the final prompt token to be forwarded so logits exist.
    let target = lcp.min(prompt.len().saturating_sub(1));
    if target == 0 {
        return Action::Reset;
    }
    if target == cache.history.len() && target == session_pos {
        cache.stats.reused_tokens += target as u64;
        return Action::AlreadyAt { target };
    }
    match cache.best_le(target) {
        Some((slot, ckpt_pos)) => {
            let replay = cache.history[ckpt_pos..target].to_vec();
            cache.stats.replayed_tokens += replay.len() as u64;
            cache.stats.reused_tokens += target as u64;
            Action::Restore {
                target,
                slot,
                ckpt_pos,
                replay,
            }
        }
        None => {
            cache.stats.fallback_resets += 1;
            Action::Reset
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cache() -> PrefixCache {
        PrefixCache::new(4).expect("cache")
    }

    #[test]
    fn lcp_is_exact_prefix_length() {
        assert_eq!(common_prefix_len(&[1, 2, 3, 4], &[1, 2, 9]), 2);
        assert_eq!(common_prefix_len(&[1, 2], &[1, 2, 3]), 2);
        assert_eq!(common_prefix_len(&[], &[1]), 0);
        assert_eq!(common_prefix_len(&[1], &[2]), 0);
    }

    #[test]
    fn rings_evict_oldest_and_tie_prefers_prompt() {
        let mut c = cache();
        let p1 = c.reserve(true, 10);
        c.commit(p1, 10, true);
        let r1 = c.reserve(false, 20);
        c.commit(r1, 20, false);
        assert_eq!(c.best_le(20), Some((r1, 20)));
        assert_eq!(c.best_le(10), Some((p1, 10)));

        // fill and wrap the prompt ring
        for i in 0..PREFIX_PROMPT_SLOTS {
            let idx = c.reserve(true, 100 + i);
            c.commit(idx, 100 + i, true);
        }
        assert_eq!(c.best_le(10), None);
        assert_eq!(c.best_le(103).map(|x| x.1), Some(103));

        // same position in both rings: prompt wins
        let mut c2 = cache();
        let pr = c2.reserve(true, 50);
        c2.commit(pr, 50, true);
        let ro = c2.reserve(false, 50);
        c2.commit(ro, 50, false);
        assert_eq!(c2.best_le(50), Some((pr, 50)));
    }

    #[test]
    fn reset_clears_metadata_not_stats() {
        let mut c = cache();
        c.record_tokens(&[1, 2, 3]);
        let i = c.reserve(true, 3);
        c.commit(i, 3, true);
        c.stats.requests = 7;
        c.clear_metadata();
        assert!(c.history.is_empty());
        assert_eq!(c.best_le(100), None);
        assert_eq!(c.stats.requests, 7);
    }

    #[test]
    fn plan_leaves_last_token_and_uses_best_checkpoint() {
        let mut c = cache();
        c.record_tokens(&[1, 2, 3, 4, 5]);
        let i = c.reserve(true, 4);
        c.commit(i, 4, true);
        match plan(&mut c, &[1, 2, 3, 4, 5], 5) {
            Action::Restore {
                target,
                slot,
                ckpt_pos,
                replay,
            } => {
                assert_eq!(target, 4);
                assert_eq!(slot, i);
                assert_eq!(ckpt_pos, 4);
                assert!(replay.is_empty());
            }
            _ => panic!("expected restore"),
        }
        // Entire history is a prefix of a longer prompt: no restore needed.
        let mut c2 = cache();
        c2.record_tokens(&[1, 2, 3]);
        match plan(&mut c2, &[1, 2, 3, 9], 3) {
            Action::AlreadyAt { target } => assert_eq!(target, 3),
            _ => panic!("expected already-at"),
        }
        // No checkpoint <= target: full reset.
        let mut c3 = cache();
        c3.record_tokens(&[1, 2, 3, 4]);
        match plan(&mut c3, &[1, 2, 9], 4) {
            Action::Reset => {}
            _ => panic!("expected reset"),
        }
    }
}
