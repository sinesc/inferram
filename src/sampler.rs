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

/// Sample one token id from `logits` (length == vocab).
/// Returns None only if every entry is -inf (caller treats it as a hard stop).
pub fn sample(
    logits: &[f32],
    temp: f32,
    top_k: usize,
    top_p: f32,
    rng: &mut SplitMix64,
) -> Option<u32> {
    let n = logits.len();
    if n == 0 {
        return None;
    }

    // 1. candidates: everything the model left a finite logit for. Ids are not
    //    filtered here - stop tokens must stay samplable (see the module docs),
    //    and llama.cpp-style engines ban nothing by default.
    let mut cand: Vec<usize> = Vec::with_capacity(n);
    for (i, &l) in logits.iter().enumerate() {
        if l == f32::NEG_INFINITY {
            continue;
        }
        cand.push(i);
    }
    if cand.is_empty() {
        return None;
    }

    // 2. temperature
    let t = if temp > 0.0 { temp } else { f32::MAX }; // <= 0 -> greedy shortcut below
    let greedy = temp <= 0.0;

    // 3. top-k
    if !greedy && top_k > 0 && top_k < cand.len() {
        // keep exactly the k highest scores. The sort is stable and cand is in
        // ascending id order, so ties go to the lower id (the same rule the
        // greedy branch uses); a threshold-based cut would keep the whole tied
        // block and make top-k a no-op on flat distributions.
        cand.sort_by(|&a, &b| {
            let ka = logits[a] / t;
            let kb = logits[b] / t;
            kb.partial_cmp(&ka).unwrap_or(std::cmp::Ordering::Equal)
        });
        cand.truncate(top_k);
    }

    if greedy {
        // argmax over candidates, ties by lower id
        let mut best = cand[0];
        for &i in &cand {
            if logits[i] > logits[best] {
                best = i;
            }
        }
        return Some(best as u32);
    }

    // 4. softmax over candidates, then top-p truncation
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

    // top-p cuts on cumulative PROBABILITY, so it needs the whole mass first:
    // these exponentials are unnormalised (the top one is exactly 1.0), and
    // comparing them against a fraction of 1 truncated every request to a
    // single candidate - i.e. sampling silently degraded to greedy and
    // temperature / top-k / top-p never did anything.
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

    // 5. sample from the kept prefix
    let mut r = rng.next_f64() * kept;
    for &(id, p) in &pairs {
        r -= p as f64;
        if r <= 0.0 {
            return Some(id as u32);
        }
    }
    // floating point: fall through to the last kept candidate
    Some(pairs[pairs.len() - 1].0 as u32)
}

/// Highest logit, ties to the lower id (the same rule the greedy branch of
/// `sample` uses). NaN logits lose to any number, so they cannot panic.
pub fn argmax(logits: &[f32]) -> Option<u32> {
    let mut best: Option<(u32, f32)> = None;
    for (i, &l) in logits.iter().enumerate() {
        match best {
            None => best = Some((i as u32, l)),
            Some((_, b)) => {
                // strict Greater: ties keep the lower id, NaN never wins
                if matches!(l.partial_cmp(&b), Some(std::cmp::Ordering::Greater)) {
                    best = Some((i as u32, l));
                }
            }
        }
    }
    best.map(|(i, _)| i)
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
        // greedy: the argmax decides, so a stop token is seen before sampling
        if let Some(a) = argmax(logits) {
            if stop_ids.contains(&a) {
                return None;
            }
        }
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
