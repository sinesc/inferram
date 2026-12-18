//! Sampling: greedy / temperature / top-k / top-p over a token's logits, with
//! a hand-rolled SplitMix64 PRNG.
//!
//! Pipeline (applied in order):
//! 1. drop tokens the model or a logit bias prohibited (logits of -inf);
//! 2. temperature: `logit / temp` (temp <= 0 means greedy, no RNG);
//! 3. top-k: keep the k highest logits;
//! 4. top-p: sort descending, keep the smallest prefix whose cumulative
//!    probability reaches p, renormalise;
//! 5. sample one token from the resulting categorical distribution.
//!
//! Nothing is masked by id here, control tokens included: a model stops by
//! SAMPLING its end-of-turn token, so hiding those ids would make stopping
//! impossible at any temperature > 0 (and would silently renormalise the whole
//! distribution at exactly the points where the model wants to end). The
//! generation loop owns stop handling: it checks the sampled id against
//! `Tokenizer::stop_ids()` and does not feed it back. Banning a token is a
//! deliberate per-request choice (logit bias), not a sampler default.

/// SplitMix64 (public-domain algorithm, Vigna). Good enough for sampling;
/// identical across runs for a fixed seed.
pub struct SplitMix64(pub u64);

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    /// Next 64-bit state and output.
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }

    /// Uniform f64 in [0, 1), 53-bit mantissa (as in SplitMix64-based engines).
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }
}

thread_local! {
    /// Candidate scratch reused across tokens: `(scaled logit, id)`. Keeping it
    /// here avoids the ~2 MB candidate vector the sampler used to allocate per
    /// token (and the 4 MB sorted-pair vector before it).
    static SCRATCH: std::cell::RefCell<Vec<(f32, u32)>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// Ceiling of the ordered prefix: top-p walks a pre-sorted prefix of this many
/// candidates before falling back to sorting the remaining tail.
const TOP_M: usize = 1024;

/// Total order used for every selection and sort: scaled logit descending, then
/// id ascending. Ties therefore go to the lower id, exactly like the old stable
/// sort over ascending-id candidates. Scores are finite for realistic inputs, so
/// `partial_cmp` is a total order.
fn by_score(a: &(f32, u32), b: &(f32, u32)) -> std::cmp::Ordering {
    b.0.partial_cmp(&a.0)
        .unwrap_or(std::cmp::Ordering::Equal)
        .then(a.1.cmp(&b.1))
}

/// Sample one token id from `logits` (length == vocab).
/// Returns None only if every entry is -inf / NaN (caller treats it as a hard
/// stop). `temp <= 0` is greedy and never draws from `rng`.
pub fn sample(
    logits: &[f32],
    temp: f32,
    top_k: usize,
    top_p: f32,
    rng: &mut SplitMix64,
) -> Option<u32> {
    if logits.is_empty() {
        return None;
    }
    if temp <= 0.0 {
        return argmax(logits);
    }

    SCRATCH.with(|cell| {
        let mut pairs = cell.borrow_mut();
        pairs.clear();
        pairs.reserve(logits.len());

        // 1. candidates: everything the model left a finite logit for (-inf is
        //    the prohibition mask; NaN is dropped too). Ids are not filtered
        //    here - stop tokens must stay samplable (see the module docs).
        let mut max = f32::NEG_INFINITY;
        for (i, &l) in logits.iter().enumerate() {
            if !l.is_finite() {
                continue;
            }
            // division, not reciprocal-multiply, to keep the scaling bit-identical
            let s = l / temp;
            if s > max {
                max = s;
            }
            pairs.push((s, i as u32));
        }
        if pairs.is_empty() {
            return None;
        }

        // 2. normaliser: the whole mass is needed before any truncation, summed
        //    in id order. exp() is never stored - recomputing it for the kept
        //    candidates is cheaper than writing 1 MB of exponentials per token.
        let total: f64 = pairs.iter().map(|&(s, _)| (s - max).exp() as f64).sum();

        // 3. no truncation: no ordering required, walk the candidates in id order
        let cut_k = top_k > 0 && top_k < pairs.len();
        let cut_p = top_p > 0.0 && top_p < 1.0;
        if !cut_k && !cut_p {
            let mut r = rng.next_f64() * total;
            for &(s, id) in pairs.iter() {
                r -= (s - max).exp() as f64;
                if r <= 0.0 {
                    return Some(id);
                }
            }
            // floating point: fall through to the last candidate
            return pairs.last().map(|&(_, id)| id);
        }

        // 4. ordered path (top-k and/or top-p active)
        let cap = if cut_k { top_k } else { pairs.len() };
        if cap < pairs.len() {
            pairs.select_nth_unstable_by(cap, by_score);
            pairs.truncate(cap);
        }
        let m = cap.min(TOP_M);
        if m < cap {
            pairs[..cap].select_nth_unstable_by(m, by_score);
            pairs[..m].sort_unstable_by(by_score);
        } else {
            pairs.sort_unstable_by(by_score);
        }

        // top-p cut on cumulative PROBABILITY from the sorted prefix; only if
        // the nucleus exceeds TOP_M candidates is the unsorted tail ordered
        let keep = if cut_p {
            let target = top_p as f64 * total;
            let mut cum = 0.0f64;
            let mut keep = cap;
            let mut reached = false;
            for i in 0..m {
                cum += (pairs[i].0 - max).exp() as f64;
                if cum >= target {
                    keep = i + 1;
                    reached = true;
                    break;
                }
            }
            if !reached && cap > m {
                pairs[m..cap].sort_unstable_by(by_score);
                for i in m..cap {
                    cum += (pairs[i].0 - max).exp() as f64;
                    if cum >= target {
                        keep = i + 1;
                        break;
                    }
                }
            }
            keep.max(1)
        } else {
            cap
        };

        // 5. sample from the kept set
        let kept: f64 = pairs[..keep]
            .iter()
            .map(|&(s, _)| (s - max).exp() as f64)
            .sum();
        let mut r = rng.next_f64() * kept;
        for &(s, id) in &pairs[..keep] {
            r -= (s - max).exp() as f64;
            if r <= 0.0 {
                return Some(id);
            }
        }
        // floating point: fall through to the last kept candidate
        Some(pairs[keep - 1].1)
    })
}

/// Highest logit, ties to the lower id. NaN and -inf entries are not candidates
/// (so a leading NaN no longer wins), and a slice with no finite entry returns
/// None. Four independent lanes break the compare dependency chain that made
/// the scalar loop take 127-200 us over the 248 320-entry vocabulary.
pub fn argmax(logits: &[f32]) -> Option<u32> {
    // Four independent (value, index) lanes, unrolled by hand so the compares
    // do not chain: ~50 us over the 248 320-entry vocabulary vs ~140 us for a
    // serial loop and ~200 us for the original match-based version.
    let mut v = [f32::NEG_INFINITY; 4];
    let mut id = [u32::MAX; 4];
    let mut base = 0usize;
    let (chunks, tail) = logits.as_chunks::<4>();
    for c in chunks {
        let [l0, l1, l2, l3] = *c;
        if l0 > v[0] {
            v[0] = l0;
            id[0] = base as u32;
        }
        if l1 > v[1] {
            v[1] = l1;
            id[1] = (base + 1) as u32;
        }
        if l2 > v[2] {
            v[2] = l2;
            id[2] = (base + 2) as u32;
        }
        if l3 > v[3] {
            v[3] = l3;
            id[3] = (base + 3) as u32;
        }
        base += 4;
    }
    for (k, &l) in tail.iter().enumerate() {
        if l > v[0] {
            v[0] = l;
            id[0] = (base + k) as u32;
        }
    }
    let mut best_v = f32::NEG_INFINITY;
    let mut best_i = u32::MAX;
    for j in 0..4 {
        if id[j] == u32::MAX {
            continue;
        }
        if v[j] > best_v || (v[j] == best_v && id[j] < best_i) {
            best_v = v[j];
            best_i = id[j];
        }
    }
    (best_i != u32::MAX).then_some(best_i)
}

/// One generation step: sample, then apply the stop rule.
///
/// `Some(id)` means the caller should emit and feed back that token; `None`
/// means generation is over, because the model chose a stop token (greedily:
/// because the argmax is one), or because every candidate is prohibited.
///
/// This lives next to the sampler so the CLI and the HTTP server cannot drift
/// apart on when a turn ends - the split between "caller checks stops" and
/// "sampler hides control tokens" is exactly what made the model unable to
/// stop at temperature > 0.
pub fn sample_step(
    logits: &[f32],
    temp: f32,
    top_k: usize,
    top_p: f32,
    rng: &mut SplitMix64,
    stop_ids: &[u32],
) -> Option<u32> {
    if temp <= 0.0 {
        // greedy: one scan decides the token; a stop token ends the turn
        let id = argmax(logits)?;
        return if stop_ids.contains(&id) {
            None
        } else {
            Some(id)
        };
    }
    let next = sample(logits, temp, top_k, top_p, rng)?;
    if stop_ids.contains(&next) {
        None
    } else {
        Some(next)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn argmax_prefers_lower_id_on_ties() {
        let mut logits = vec![0.0f32; 10];
        logits[3] = 5.0;
        logits[7] = 5.0;
        assert_eq!(argmax(&logits), Some(3));
        assert_eq!(argmax(&[]), None);
        // a NaN logit must not panic and must not win
        let mut with_nan = vec![1.0f32; 4];
        with_nan[2] = f32::NAN;
        assert_eq!(argmax(&with_nan), Some(0));
    }

    #[test]
    fn argmax_skips_non_finite_and_handles_tail() {
        // leading NaN no longer wins
        assert_eq!(argmax(&[f32::NAN, 1.0, 2.0, 2.0]), Some(2));
        // all NaN / all -inf / empty -> None
        assert_eq!(argmax(&[f32::NAN; 5]), None);
        assert_eq!(argmax(&[f32::NEG_INFINITY; 5]), None);
        assert_eq!(argmax(&[]), None);
        // ties spanning lanes keep the lower id
        let mut tied = vec![1.0f32; 16];
        tied[0] = 5.0;
        tied[4] = 5.0;
        tied[8] = 5.0;
        assert_eq!(argmax(&tied), Some(0));
        // non-multiple-of-4 length still finds the tail maximum
        let mut tail = vec![0.0f32; 11];
        tail[10] = 3.5;
        assert_eq!(argmax(&tail), Some(10));
        // -inf and NaN mixed with a finite maximum
        assert_eq!(
            argmax(&[f32::NEG_INFINITY, f32::NAN, -3.0, f32::NEG_INFINITY]),
            Some(2)
        );
    }

    #[test]
    fn sample_greedy_equals_argmax() {
        let mut logits = vec![0.3f32; 101];
        logits[57] = 4.0;
        logits[3] = f32::NAN;
        let mut rng = SplitMix64::new(11);
        for temp in [0.0f32, -0.5] {
            assert_eq!(sample(&logits, temp, 0, 1.0, &mut rng), argmax(&logits));
            assert_eq!(sample(&logits, temp, 5, 0.5, &mut rng), argmax(&logits));
        }
        // empty and all-prohibited
        assert_eq!(sample(&[], 1.0, 0, 1.0, &mut rng), None);
        assert_eq!(
            sample(&[f32::NEG_INFINITY; 100], 1.0, 0, 1.0, &mut rng),
            None
        );
        assert_eq!(
            sample(&[f32::NEG_INFINITY; 100], 0.0, 0, 1.0, &mut rng),
            None
        );
    }

    #[test]
    fn sample_step_stops_on_stop_tokens() {
        let stop = [248046u32, 248044];
        let mut logits = vec![-40.0f32; 248100];
        logits[500] = 2.0;
        logits[248046] = 9.0; // the model wants to end the turn
        let mut rng = SplitMix64::new(3);
        // greedy: argmax is a stop token -> no token, generation over
        assert_eq!(sample_step(&logits, 0.0, 0, 1.0, &mut rng, &stop), None);
        // sampled: the stop token is reachable and ends the turn
        assert_eq!(sample_step(&logits, 1.0, 0, 1.0, &mut rng, &stop), None);
        // with the stop token prohibited by logit bias, sampling continues
        logits[248046] = f32::NEG_INFINITY;
        assert_eq!(
            sample_step(&logits, 0.0, 0, 1.0, &mut rng, &stop),
            Some(500)
        );
        // a different id is not a stop
        logits[900] = 12.0;
        assert_eq!(
            sample_step(&logits, 0.7, 40, 0.9, &mut rng, &stop),
            Some(900)
        );
    }

    #[test]
    fn splitmix64_known_values() {
        // reference sequence for seed 0 (public-domain algorithm)
        let mut rng = SplitMix64::new(0);
        assert_eq!(rng.next_u64(), 0xE220A8397B1DCDAF);
        assert_eq!(rng.next_u64(), 0x6E789E6AA1B965F4);
        let f = SplitMix64::new(42).next_f64();
        assert!((0.0..1.0).contains(&f));
    }

    #[test]
    fn greedy_picks_argmax() {
        let logits = [0.1f32, 5.0, 0.2, 3.0];
        let mut rng = SplitMix64::new(1);
        assert_eq!(sample(&logits, 0.0, 0, 1.0, &mut rng), Some(1));
        // negative temp also means greedy
        assert_eq!(sample(&logits, -1.0, 0, 1.0, &mut rng), Some(1));
        // temp > 0 but top_k = 1 is still the argmax deterministically
        assert_eq!(sample(&logits, 1.0, 1, 1.0, &mut rng), Some(1));
    }

    #[test]
    fn control_tokens_are_sampleable() {
        // A peaked control token MUST be returned: it is how the model stops.
        // Masking the control range away was the "model cannot stop" bug - at
        // temp > 0 there was then no path to a stop token at all, only to
        // max_tokens, plus tail garbage at every natural stop point.
        // The -40 background keeps the rest of the vocab off the distribution
        // so these assertions are about ids, not about RNG luck.
        let mut logits = vec![-40.0f32; 248080];
        logits[100] = 2.0;
        logits[248046] = 9.0; // im_end
        let mut rng = SplitMix64::new(7);
        assert_eq!(sample(&logits, 0.0, 0, 1.0, &mut rng), Some(248046));
        assert_eq!(sample(&logits, 1.0, 0, 1.0, &mut rng), Some(248046));
        // -inf still means prohibited
        let mut only = vec![f32::NEG_INFINITY; 248080];
        only[248044] = 5.0;
        assert_eq!(sample(&only, 0.0, 0, 1.0, &mut rng), Some(248044));
        // everything prohibited -> None
        let none = vec![f32::NEG_INFINITY; 1000];
        assert_eq!(sample(&none, 0.0, 0, 1.0, &mut rng), None);
    }

    #[test]
    fn deterministic_given_seed() {
        let mut rng1 = SplitMix64::new(123);
        let mut rng2 = SplitMix64::new(123);
        let logits: Vec<f32> = (0..1000).map(|i| ((i * 37) % 101) as f32).collect();
        for _ in 0..50 {
            let a = sample(&logits, 0.8, 40, 0.9, &mut rng1);
            let b = sample(&logits, 0.8, 40, 0.9, &mut rng2);
            assert_eq!(a, b);
        }
    }

    #[test]
    fn top_p_truncates_tail() {
        // one dominant logit: top-p keeps effectively one candidate, always returns it
        let mut logits = vec![-5.0f32; 50];
        logits[3] = 20.0;
        let mut rng = SplitMix64::new(5);
        for _ in 0..20 {
            assert_eq!(sample(&logits, 1.0, 0, 0.9, &mut rng), Some(3));
        }
    }

    #[test]
    fn temperature_zero_ignores_rng_path() {
        // uniform logits: greedy always picks id 0 (first max, ties -> lower id)
        let logits = vec![1.0f32; 100];
        let mut rng = SplitMix64::new(9);
        assert_eq!(sample(&logits, 0.0, 0, 1.0, &mut rng), Some(0));
    }
}

#[cfg(test)]
mod stochastic_tests {
    use super::*;

    #[test]
    fn sampling_actually_uses_the_rng() {
        // a wide, gently sloped distribution: different seeds must land on
        // different ids (a collapsed RNG would make every request identical)
        let logits: Vec<f32> = (0..5000).map(|i| 4.0 - (i as f32) * 0.002).collect();
        let mut seen = std::collections::HashSet::new();
        for seed in 0..40u64 {
            let mut rng = SplitMix64::new(seed);
            let id = sample(&logits, 1.0, 0, 1.0, &mut rng).expect("candidates");
            seen.insert(id);
        }
        assert!(
            seen.len() > 10,
            "sampling collapsed to {} distinct ids over 40 seeds",
            seen.len()
        );
        // same seed -> same id (reproducibility)
        let a = sample(&logits, 1.0, 0, 1.0, &mut SplitMix64::new(7));
        let b = sample(&logits, 1.0, 0, 1.0, &mut SplitMix64::new(7));
        assert_eq!(a, b);
    }

    #[test]
    fn high_temperature_flattens() {
        // peaked by 8 logits: at temp 4 the runner-up wins often, at 0.5 never
        let mut logits = vec![0.0f32; 2];
        logits[0] = 8.0;
        let mut cold = 0;
        for seed in 0..50u64 {
            if sample(&logits, 0.5, 0, 1.0, &mut SplitMix64::new(seed)) == Some(0) {
                cold += 1;
            }
        }
        assert_eq!(cold, 50, "low temperature must stay (near-)greedy");
        let mut hot = 0;
        for seed in 0..50u64 {
            if sample(&logits, 8.0, 0, 1.0, &mut SplitMix64::new(seed)) == Some(0) {
                hot += 1;
            }
        }
        assert!(hot < 45, "high temperature must diversify, got {}", hot);
    }
}

#[cfg(test)]
mod nucleus_tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn top_p_keeps_a_prefix_not_only_the_top() {
        // Regression for the unnormalised cumulative bug: comparing the raw
        // exponentials (top one always exactly 1.0) against a fraction of 1
        // truncated EVERY request to the single best candidate, so top-p, top-k
        // and temperature silently did nothing.
        let logits = vec![1.0f32; 100];
        let mut seen = HashSet::new();
        for seed in 0..300u64 {
            let mut rng = SplitMix64::new(seed);
            seen.insert(sample(&logits, 1.0, 0, 0.5, &mut rng).unwrap());
        }
        assert!(
            seen.len() >= 30,
            "top_p 0.5 over a uniform distribution reached only {} ids",
            seen.len()
        );
        // a narrow nucleus still concentrates
        let mut top = 0;
        for seed in 0..300u64 {
            let mut rng = SplitMix64::new(seed);
            if sample(&logits, 1.0, 2, 1.0, &mut rng).unwrap() < 2 {
                top += 1;
            }
        }
        assert_eq!(top, 300, "top_k 2 must confine the pick to the best two");
    }
}

#[cfg(test)]
mod ordered_path_tests {
    use super::*;

    /// The pre-rewrite sampler: full-vocab sort, sorted-order softmax and
    /// sorted-order draw. The new ordered path must reproduce its picks for the
    /// same seed whenever ordering is exercised (top-k / top-p active).
    fn reference_sample(
        logits: &[f32],
        temp: f32,
        top_k: usize,
        top_p: f32,
        rng: &mut SplitMix64,
    ) -> Option<u32> {
        let n = logits.len();
        if n == 0 || temp <= 0.0 {
            return argmax(logits);
        }
        let mut cand: Vec<usize> = Vec::with_capacity(n);
        for (i, &l) in logits.iter().enumerate() {
            if !l.is_finite() {
                continue;
            }
            cand.push(i);
        }
        if cand.is_empty() {
            return None;
        }
        let t = temp;
        if top_k > 0 && top_k < cand.len() {
            cand.sort_by(|&a, &b| {
                let ka = logits[a] / t;
                let kb = logits[b] / t;
                kb.partial_cmp(&ka).unwrap_or(std::cmp::Ordering::Equal)
            });
            cand.truncate(top_k);
        }
        let mut pairs: Vec<(usize, f32)> = cand.iter().map(|&i| (i, logits[i] / t)).collect();
        pairs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        let mut max = f32::NEG_INFINITY;
        for &(_, s) in &pairs {
            if s > max {
                max = s;
            }
        }
        for p in &mut pairs {
            p.1 = (p.1 - max).exp();
        }
        let total: f64 = pairs.iter().map(|(_, p)| *p as f64).sum();
        let target = if top_p > 0.0 && top_p < 1.0 {
            top_p as f64 * total
        } else {
            total
        };
        let mut keep = pairs.len();
        let mut cum = 0.0f64;
        for (i, (_, p)) in pairs.iter().enumerate() {
            cum += *p as f64;
            if cum >= target {
                keep = i + 1;
                break;
            }
        }
        pairs.truncate(keep.max(1));
        let kept: f64 = pairs.iter().map(|(_, p)| *p as f64).sum();
        let mut r = rng.next_f64() * kept;
        for &(id, p) in &pairs {
            r -= p as f64;
            if r <= 0.0 {
                return Some(id as u32);
            }
        }
        Some(pairs[pairs.len() - 1].0 as u32)
    }

    #[test]
    fn top_p_cut_inside_prefix_matches_reference() {
        // sharp-enough distribution that the nucleus finishes well inside the
        // TOP_M ordered prefix
        let logits: Vec<f32> = (0..2000).map(|i| -0.01 * i as f32).collect();
        for seed in 0..50u64 {
            let mut a = SplitMix64::new(seed);
            let mut b = SplitMix64::new(seed);
            let got = sample(&logits, 1.0, 0, 0.9, &mut a);
            let want = reference_sample(&logits, 1.0, 0, 0.9, &mut b);
            assert_eq!(got, want, "seed {seed}");
        }
    }

    #[test]
    fn top_p_tail_fallback_matches_reference() {
        // uniform over 5000: 99% of the mass needs 4950 candidates, far beyond
        // TOP_M, so the tail-sort fallback is the only way to get the set right
        let logits = vec![1.0f32; 5000];
        for seed in 0..50u64 {
            let mut a = SplitMix64::new(seed);
            let mut b = SplitMix64::new(seed);
            let got = sample(&logits, 1.0, 0, 0.99, &mut a);
            let want = reference_sample(&logits, 1.0, 0, 0.99, &mut b);
            assert_eq!(got, want, "seed {seed}");
        }
    }

    #[test]
    fn top_k_above_top_m_keeps_the_right_set() {
        // strictly descending scores: the top 2000 by score is ids 0..2000
        let logits: Vec<f32> = (0..5000).map(|i| (5000 - i) as f32 * 0.001).collect();
        for seed in 0..200u64 {
            let id = sample(&logits, 1.0, 2000, 1.0, &mut SplitMix64::new(seed)).unwrap();
            assert!(id < 2000, "seed {seed} picked {id} outside the top 2000");
        }
        // top_k with a top-p cut on top must still stay inside the kept set
        for seed in 0..100u64 {
            let id = sample(&logits, 1.0, 2000, 0.5, &mut SplitMix64::new(seed)).unwrap();
            assert!(id < 2000, "seed {seed} picked {id} outside the top 2000");
        }
    }

    #[test]
    fn ties_at_truncation_boundary_go_to_lower_id() {
        // flat logits: top_k = 10 must keep ids 0..10, never an arbitrary tie
        let logits = vec![1.0f32; 100];
        for seed in 0..200u64 {
            let id = sample(&logits, 1.0, 10, 1.0, &mut SplitMix64::new(seed)).unwrap();
            assert!(id < 10, "seed {seed} picked tied id {id} beyond top_k");
        }
        // top-p on a flat distribution keeps a prefix by id order too
        for seed in 0..200u64 {
            let id = sample(&logits, 1.0, 0, 0.5, &mut SplitMix64::new(seed)).unwrap();
            assert!(
                id <= 50,
                "seed {seed} picked tied id {id} beyond the nucleus"
            );
        }
    }

    #[test]
    fn sampled_stop_token_is_a_candidate() {
        // a stop token must remain reachable and end the turn when sampled
        let stop = [7u32];
        let mut logits = vec![-40.0f32; 100];
        logits[7] = 5.0;
        logits[9] = 3.0;
        let mut ended = 0;
        for seed in 0..100u64 {
            let mut rng = SplitMix64::new(seed);
            match sample_step(&logits, 1.0, 0, 1.0, &mut rng, &stop) {
                None => ended += 1,
                Some(id) => assert_eq!(id, 9, "seed {seed}"),
            }
        }
        // p(stop) = e^0 / (e^0 + e^-2 + ...) ~ 0.88
        assert!(ended >= 60, "stop token only sampled {ended}/100 times");
    }
}
