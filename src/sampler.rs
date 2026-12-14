//! Sampling: greedy / temperature / top-k / top-p over a token's logits, with
//! a hand-rolled SplitMix64 PRNG.
//!
//! Pipeline (applied in order):
//! 1. mask logit-prohibited control tokens (pad / PLE-EOS 248044, im_start,
//!    control-range specials) so generation cannot re-enter them;
//! 2. temperature: `logit / temp` (temp <= 0 means greedy, no RNG);
//! 3. top-k: keep the k highest logits;
//! 4. top-p: sort descending, keep the smallest prefix whose cumulative
//!    probability reaches p, renormalise;
//! 5. sample one token from the resulting categorical distribution.
//!
//! Stop tokens (im_end / pad) are checked by the caller BEFORE sampling, so
//! they never need to be masked.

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

    // 1. mask prohibited control tokens: the type-3 control range (the
    //    artifact places 33 of them at ids 248044..=248076, which covers
    //    pad/PLE-EOS 248044, im_start 248045 and im_end 248046) plus the
    //    pad token for artefacts that place it elsewhere. Cheap range check,
    //    no tokenizer needed.
    const CTRL_LO: u32 = 248044;
    const CTRL_HI: u32 = 248077;
    const PAD_ID: u32 = 248044;

    let mut cand: Vec<usize> = Vec::with_capacity(n);
    for (i, &l) in logits.iter().enumerate() {
        let u = i as u32;
        if l == f32::NEG_INFINITY {
            continue;
        }
        if (CTRL_LO..CTRL_HI).contains(&u) || u == PAD_ID {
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
        // partial select: nth-largest by score
        let mut idx = cand.clone();
        idx.sort_by(|&a, &b| {
            let ka = logits[a] / t;
            let kb = logits[b] / t;
            kb.partial_cmp(&ka).unwrap_or(std::cmp::Ordering::Equal)
        });
        let cut = logits[idx[top_k - 1]] / t;
        cand.retain(|&i| logits[i] / t >= cut);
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

    let mut keep = 0usize;
    let mut cum = 0.0f64;
    let target = if top_p > 0.0 && top_p < 1.0 {
        top_p as f64
    } else {
        1.0
    };
    for (i, (_, p)) in pairs.iter().enumerate() {
        cum += *p as f64;
        keep = i + 1;
        if cum >= target {
            break;
        }
    }
    pairs.truncate(keep.max(1));
    let total: f64 = pairs.iter().map(|(_, p)| *p as f64).sum();

    // 5. sample
    let mut r = rng.next_f64() * total;
    for &(id, p) in &pairs {
        r -= p as f64;
        if r <= 0.0 {
            return Some(id as u32);
        }
    }
    // floating point: fall through to the last kept candidate
    Some(pairs[pairs.len() - 1].0 as u32)
}

#[cfg(test)]
mod tests {
    use super::*;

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
    fn control_tokens_are_masked() {
        // logits peaked on a control token -> must fall through to the best normal one
        let mut logits = vec![-1.0f32; 248080];
        logits[100] = 2.0;
        logits[248045] = 9.0; // im_start
        logits[248076] = 9.0; // top of the control range
        let mut rng = SplitMix64::new(7);
        assert_eq!(sample(&logits, 0.0, 0, 1.0, &mut rng), Some(100));
        // all-non-control candidates masked away -> None
        let mut only = vec![f32::NEG_INFINITY; 248080];
        only[248044] = 5.0;
        only[248046] = 5.0;
        // 248044 and 248046 are inside the masked control range
        assert_eq!(sample(&only, 0.0, 0, 1.0, &mut rng), None);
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
