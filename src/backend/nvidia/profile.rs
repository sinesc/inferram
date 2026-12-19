//! Decayed expert-usage profile for the nvidia expert cache (P6).
//!
//! The VRAM cache cannot hold every expert (10240 blobs of ~1.8 MiB against
//! ~7000 slots), so *which* experts are resident decides the miss rate - and a
//! miss is expensive because the routed-expert kernels of that layer cannot
//! launch until the upload lands. Plain LRU decides by recency, which is a
//! poor proxy here: routing is heavily skewed, so a rare expert that happens
//! to be seen once evicts a hot one and then gets evicted itself.
//!
//! This module keeps a sliding-window frequency estimate per (layer, expert):
//! each use adds weight, and every `period` tokens all scores are multiplied
//! by `decay`. Ranking by score turns residency into "keep the experts this
//! model actually routes to", and `coverage` reports what that is worth in
//! hits, which is what the cache policy and the CLI thresholds are set from.
//!
//! Residency is semantically invisible: a selected expert that is not
//! resident is fetched and used identically, so the profile can only change
//! speed, never results.

use crate::backend::cpu::model::ModelError;
use crate::backend::R;

/// File magic + version. Bump the version when the layout changes; loading a
/// mismatched file is an error the caller can choose to ignore (a profile is
/// a cache hint, not model data).
pub const PROFILE_MAGIC: &[u8; 8] = b"INFEPRO1";

/// bytes before the score array: magic + n_layer + n_expert + reserved
const HEADER_LEN: usize = 20;

#[derive(Clone, Debug)]
pub struct ExpertProfile {
    n_layer: usize,
    n_expert: usize,
    /// layer-major scores: `score[layer * n_expert + expert]`
    score: Vec<f32>,
    /// tokens recorded since the last decay pass
    since_decay: u32,
    /// tokens between decay passes
    period: u32,
    /// multiplicative decay per pass (0.9 keeps ~10 tokens of window)
    decay: f32,
    /// total recorded weight (for coverage reporting)
    total: f64,
    /// per-layer maximum score (maintained so priorities can be compared
    /// across decay epochs; see `relative_score`)
    layer_max: Vec<f32>,
    /// number of record() calls
    uses: u64,
}

impl ExpertProfile {
    /// A fresh profile. `period` / `decay` follow Strata's mid-coverage cache
    /// defaults (it adapts between every-4 and every-2 tokens, decay 0.70 to
    /// 0.92); every 2 tokens at 0.85 keeps a ~13-token window, which tracks
    /// topic changes without letting one hot streak pin an expert forever.
    pub fn new(n_layer: usize, n_expert: usize) -> Self {
        ExpertProfile {
            n_layer,
            n_expert,
            score: vec![0.0; n_layer * n_expert],
            since_decay: 0,
            period: 2,
            decay: 0.85,
            total: 0.0,
            layer_max: vec![0.0; n_layer],
            uses: 0,
        }
    }

    pub fn n_layer(&self) -> usize {
        self.n_layer
    }
    pub fn n_expert(&self) -> usize {
        self.n_expert
    }

    fn idx(&self, layer: usize, expert: usize) -> Option<usize> {
        if layer < self.n_layer && expert < self.n_expert {
            Some(layer * self.n_expert + expert)
        } else {
            None
        }
    }

    /// Record that a token routed to `expert` in `layer`.
    pub fn record(&mut self, layer: usize, expert: usize) {
        let Some(i) = self.idx(layer, expert) else {
            return;
        };
        self.score[i] += 1.0;
        if self.score[i] > self.layer_max[layer] {
            self.layer_max[layer] = self.score[i];
        }
        self.total += 1.0;
        self.uses += 1;
    }

    /// End of one token: applies the decay pass every `period` tokens so old
    /// usage fades and the ranking tracks the current topic.
    pub fn end_token(&mut self) {
        self.since_decay += 1;
        if self.since_decay < self.period {
            return;
        }
        self.since_decay = 0;
        for s in self.score.iter_mut() {
            *s *= self.decay;
            // drop dust so the ranking and the file stay clean
            if *s < 1e-3 {
                *s = 0.0;
            }
        }
        for m in self.layer_max.iter_mut() {
            *m *= self.decay;
        }
        self.total *= self.decay as f64;
    }

    pub fn score(&self, layer: usize, expert: usize) -> f32 {
        self.idx(layer, expert)
            .map(|i| self.score[i])
            .unwrap_or(0.0)
    }

    /// Score relative to the hottest expert of the same layer (0..1).
    ///
    /// Uniform decay scales every score and the layer maximum identically, so
    /// this ratio is stable across decay epochs. Cache priorities stored at
    /// different times are therefore directly comparable; raw decayed scores
    /// are not (an entry last touched before several decay passes looks hotter
    /// than a freshly touched one even when its current score is lower).
    pub fn relative_score(&self, layer: usize, expert: usize) -> f32 {
        let Some(i) = self.idx(layer, expert) else {
            return 0.0;
        };
        let m = self.layer_max.get(layer).copied().unwrap_or(0.0);
        if m > 0.0 {
            (self.score[i] / m).clamp(0.0, 1.0)
        } else {
            0.0
        }
    }

    /// Experts of `layer` ordered by score, most wanted first; ties broken by
    /// id so a given profile always yields the same resident set.
    pub fn ranked(&self, layer: usize) -> Vec<usize> {
        if layer >= self.n_layer {
            return Vec::new();
        }
        let base = layer * self.n_expert;
        let mut ids: Vec<usize> = (0..self.n_expert).collect();
        ids.sort_by(|&a, &b| {
            let (sa, sb) = (self.score[base + a], self.score[base + b]);
            sb.partial_cmp(&sa)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.cmp(&b))
        });
        ids
    }

    /// Fraction of this layer's recorded routing that a cache holding the
    /// top `slots` experts would have served. 0.0 when the layer has no
    /// recorded usage yet (nothing to rank).
    pub fn coverage(&self, layer: usize, slots: usize) -> f64 {
        if layer >= self.n_layer || slots == 0 {
            return 0.0;
        }
        let base = layer * self.n_expert;
        let sum: f64 = self.score[base..base + self.n_expert]
            .iter()
            .map(|&s| s as f64)
            .sum();
        if sum <= 0.0 {
            return 0.0;
        }
        let keep = slots.min(self.n_expert);
        let mut v: Vec<f32> = self.score[base..base + self.n_expert].to_vec();
        v.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
        let hot: f64 = v[..keep].iter().map(|&s| s as f64).sum();
        hot / sum
    }

    /// Mean coverage over the layers that have recorded usage.
    pub fn mean_coverage(&self, slots_per_layer: usize) -> f64 {
        let mut acc = 0.0;
        let mut n = 0;
        for l in 0..self.n_layer {
            let c = self.coverage(l, slots_per_layer);
            if c > 0.0 {
                acc += c;
                n += 1;
            }
        }
        if n == 0 {
            0.0
        } else {
            acc / n as f64
        }
    }

    /// How many (layer, expert) pairs have any recorded usage.
    pub fn used_experts(&self) -> usize {
        self.score.iter().filter(|&&s| s > 0.0).count()
    }

    pub fn uses(&self) -> u64 {
        self.uses
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(HEADER_LEN + self.score.len() * 4);
        out.extend_from_slice(PROFILE_MAGIC);
        out.extend_from_slice(&(self.n_layer as u32).to_le_bytes());
        out.extend_from_slice(&(self.n_expert as u32).to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes()); // reserved / flags
        for &s in &self.score {
            out.extend_from_slice(&s.to_le_bytes());
        }
        out
    }

    /// Read a profile written by `to_bytes`. Geometry must match exactly -
    /// a profile from a different model or layer count is meaningless.
    pub fn from_bytes(buf: &[u8], n_layer: usize, n_expert: usize) -> R<Self> {
        if buf.len() < HEADER_LEN {
            return Err(ModelError("expert profile: too short".into()));
        }
        if &buf[0..8] != PROFILE_MAGIC {
            return Err(ModelError("expert profile: bad magic".into()));
        }
        let nl = u32::from_le_bytes(buf[8..12].try_into().unwrap()) as usize;
        let ne = u32::from_le_bytes(buf[12..16].try_into().unwrap()) as usize;
        if nl != n_layer || ne != n_expert {
            return Err(ModelError(format!(
                "expert profile: geometry {nl}x{ne}, model is {n_layer}x{n_expert}"
            )));
        }
        let count = n_layer * n_expert;
        if buf.len() < HEADER_LEN + count * 4 {
            return Err(ModelError(format!(
                "expert profile: truncated ({} bytes, need {})",
                buf.len(),
                HEADER_LEN + count * 4
            )));
        }
        let mut score = vec![0.0f32; count];
        for (i, s) in score.iter_mut().enumerate() {
            let o = HEADER_LEN + i * 4;
            *s = f32::from_le_bytes(buf[o..o + 4].try_into().unwrap());
        }
        let total = score.iter().map(|&s| s as f64).sum();
        let uses = score.iter().filter(|&&s| s > 0.0).count() as u64;
        let mut layer_max = vec![0.0f32; n_layer];
        for (l, m) in layer_max.iter_mut().enumerate() {
            let base = l * n_expert;
            *m = score[base..base + n_expert]
                .iter()
                .fold(0.0f32, |a, &b| a.max(b));
        }
        Ok(ExpertProfile {
            n_layer,
            n_expert,
            score,
            since_decay: 0,
            period: 2,
            decay: 0.85,
            total,
            layer_max,
            uses,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranking_prefers_frequency_over_recency() {
        let mut p = ExpertProfile::new(1, 4);
        // expert 2 used a lot, expert 3 used once and is the most recent
        for _ in 0..5 {
            p.record(0, 2);
        }
        p.record(0, 0);
        p.record(0, 3);
        let r = p.ranked(0);
        assert_eq!(r[0], 2);
        // ties fall back to id order, so ranking is deterministic
        assert_eq!(r[1], 0);
        assert_eq!(r[2], 3);
        assert_eq!(r[3], 1);
    }

    #[test]
    fn decay_fades_unused_experts() {
        let mut p = ExpertProfile::new(1, 3);
        p.record(0, 1);
        p.record(0, 1);
        p.record(0, 2);
        assert!(p.score(0, 1) > p.score(0, 2));
        for _ in 0..20 {
            p.record(0, 2);
            p.end_token();
        }
        // 20 tokens of exclusive use must overtake a streak that stopped
        assert!(p.score(0, 2) > p.score(0, 1));
        // and the stale streak must be fading, not just sitting there
        assert!(p.score(0, 1) < 2.0);
        // long enough without use, dust is cleared outright so the ranking
        // and the saved file do not fill up with never-routed experts
        for _ in 0..400 {
            p.end_token();
        }
        assert_eq!(p.score(0, 1), 0.0);
        // with no traffic at all the profile empties (it is a window, not a
        // permanent record), so nothing is pinned by a long-gone streak
        assert_eq!(p.used_experts(), 0);
    }

    #[test]
    fn relative_score_is_stable_across_decay_and_tracks_max() {
        let mut p = ExpertProfile::new(2, 4);
        for _ in 0..4 {
            p.record(0, 1);
        }
        p.record(0, 2);
        p.record(1, 3);
        assert!((p.relative_score(0, 1) - 1.0).abs() < 1e-6);
        assert!((p.relative_score(0, 2) - 0.25).abs() < 1e-6);
        assert!((p.relative_score(1, 3) - 1.0).abs() < 1e-6);
        let before = p.relative_score(0, 2);
        for _ in 0..10 {
            p.end_token();
        }
        // uniform decay leaves the ratio unchanged
        assert!((p.relative_score(0, 2) - before).abs() < 1e-5);
        // a newly hotter expert raises the layer maximum
        for _ in 0..20 {
            p.record(0, 3);
        }
        assert!((p.relative_score(0, 3) - 1.0).abs() < 1e-6);
        assert!(p.relative_score(0, 1) < 0.5);
    }

    #[test]
    fn coverage_curve_is_monotone_and_bounded() {
        let mut p = ExpertProfile::new(2, 8);
        // skewed: expert 0 gets half of layer 0's traffic
        for _ in 0..16 {
            p.record(0, 0);
        }
        for e in 1..8 {
            for _ in 0..2 {
                p.record(0, e);
            }
        }
        for _ in 0..10 {
            p.record(1, 5);
        }
        assert!((p.coverage(0, 1) - 16.0 / 30.0).abs() < 1e-6);
        assert!(p.coverage(0, 2) > p.coverage(0, 1));
        assert!((p.coverage(0, 8) - 1.0).abs() < 1e-6);
        // an unused layer has nothing to rank
        assert_eq!(p.coverage(1, 0), 0.0);
        assert!(p.coverage(1, 1) > 0.0);
        assert!(p.mean_coverage(1) > 0.0);
        assert_eq!(p.used_experts(), 9);
    }

    #[test]
    fn roundtrip_and_geometry_guard() {
        let mut p = ExpertProfile::new(3, 5);
        p.record(0, 1);
        p.record(2, 4);
        p.record(2, 4);
        let bytes = p.to_bytes();
        let q = ExpertProfile::from_bytes(&bytes, 3, 5).expect("load");
        assert_eq!(q.score(0, 1), p.score(0, 1));
        assert_eq!(q.score(2, 4), p.score(2, 4));
        assert_eq!(q.ranked(2)[0], 4);
        assert_eq!(q.uses(), 2);
        // wrong geometry must be refused, not silently mis-indexed
        assert!(ExpertProfile::from_bytes(&bytes, 4, 5).is_err());
        assert!(ExpertProfile::from_bytes(&bytes, 3, 6).is_err());
        assert!(ExpertProfile::from_bytes(&bytes[..12], 3, 5).is_err());
        let mut junk = bytes.clone();
        junk[0] = b'X';
        assert!(ExpertProfile::from_bytes(&junk, 3, 5).is_err());
    }
}
