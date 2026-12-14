//! Runtime-dispatched SIMD kernels (x86_64 AVX2 + FMA; scalar fallback
//! elsewhere or when the CPU lacks the features).
//!
//! Detection runs once per process. Callers MUST gate every `unsafe fn` here
//! behind the corresponding `have_*` check.
//!
//! Numerics note: the vector kernels use 8-wide accumulators and FMA, which
//! changes f32 summation order versus the scalar loops (see the parity plan -
//! near-tie flips below ~1e-3 logit margin are accepted and documented).

use std::sync::atomic::{AtomicU8, Ordering};

static FEAT: AtomicU8 = AtomicU8::new(u8::MAX); // unknown

const F_AVX2_FMA: u8 = 1;

fn detect() -> bool {
    std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
}

/// True when the AVX2+FMA kernels may be used.
pub fn have_avx2() -> bool {
    match FEAT.load(Ordering::Relaxed) {
        u8::MAX => {
            let ok = detect();
            FEAT.store(if ok { F_AVX2_FMA } else { 0 }, Ordering::Relaxed);
            ok
        }
        1 => true,
        _ => false,
    }
}

/// f32 dot product, vectorised (8 accumulators) when AVX2 is available.
/// Caller guarantees equal lengths.
#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    if have_avx2() {
        // SAFETY: feature detected above.
        unsafe { dot_avx(a, b) }
    } else {
        let mut acc = 0.0f32;
        for i in 0..a.len() {
            acc += a[i] * b[i];
        }
        acc
    }
}

/// One Q8_0 block's contribution to a dot: `d * sum_j q_j * x_j`.
/// `qs` is exactly 32 signed bytes, `x` exactly 32 floats.
#[inline]
pub fn q8_block_dot(d: f32, qs: &[u8], x: &[f32]) -> f32 {
    debug_assert_eq!(qs.len(), 32);
    debug_assert_eq!(x.len(), 32);
    if have_avx2() {
        // SAFETY: feature detected inside q8_block_dot_avx's guard pattern.
        unsafe { q8_block_dot_avx(d, qs, x) }
    } else {
        let mut acc = 0.0f32;
        for j in 0..32 {
            acc += (d * qs[j] as f32) * x[j];
        }
        acc
    }
}

// ---- AVX2 implementations ---------------------------------------------------------

#[target_feature(enable = "avx2,fma")]
unsafe fn dot_avx(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = a.len();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();
    let mut i = 0;
    while i + 32 <= n {
        acc0 = _mm256_fmadd_ps(
            _mm256_loadu_ps(a.as_ptr().add(i)),
            _mm256_loadu_ps(b.as_ptr().add(i)),
            acc0,
        );
        acc1 = _mm256_fmadd_ps(
            _mm256_loadu_ps(a.as_ptr().add(i + 8)),
            _mm256_loadu_ps(b.as_ptr().add(i + 8)),
            acc1,
        );
        acc2 = _mm256_fmadd_ps(
            _mm256_loadu_ps(a.as_ptr().add(i + 16)),
            _mm256_loadu_ps(b.as_ptr().add(i + 16)),
            acc2,
        );
        acc3 = _mm256_fmadd_ps(
            _mm256_loadu_ps(a.as_ptr().add(i + 24)),
            _mm256_loadu_ps(b.as_ptr().add(i + 24)),
            acc3,
        );
        i += 32;
    }
    let acc = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
    // tail: scalar
    let mut tail = 0.0f32;
    while i < n {
        tail += a[i] * b[i];
        i += 1;
    }
    // horizontal sum of acc + tail
    #[cfg(target_arch = "x86_64")]
    {
        hsum256(acc) + tail
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = acc;
        tail
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn hsum256(v: std::arch::x86_64::__m256) -> f32 {
    // One store + 8 scalar adds per call; called once per dot/block, so the
    // shuffle-tree micro-optimisation is not worth its bug surface.
    let mut arr = [0f32; 8];
    std::arch::x86_64::_mm256_storeu_ps(arr.as_mut_ptr(), v);
    arr.iter().sum()
}

#[target_feature(enable = "avx2,fma")]
unsafe fn q8_block_dot_avx(d: f32, qs: &[u8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    // 32 i8 -> 4 vectors of 8 i32 -> f32, FMA against x
    let mut acc = _mm256_setzero_ps();
    for chunk in 0..4 {
        let bytes = _mm_loadl_epi64(qs.as_ptr().add(chunk * 8) as *const __m128i);
        let wide = _mm256_cvtepi8_epi32(bytes);
        let f = _mm256_cvtepi32_ps(wide);
        acc = _mm256_fmadd_ps(f, _mm256_loadu_ps(x.as_ptr().add(chunk * 8)), acc);
    }
    #[cfg(target_arch = "x86_64")]
    let qsum = hsum256(acc);
    #[cfg(not(target_arch = "x86_64"))]
    let qsum = 0.0f32;
    d * qsum
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detection_runs() {
        let _ = have_avx2();
    }

    #[test]
    fn dot_matches_scalar_within_tolerance() {
        let a: Vec<f32> = (0..1000).map(|i| ((i * 17) % 97) as f32 * 0.01).collect();
        let b: Vec<f32> = (0..1000).map(|i| ((i * 31) % 89) as f32 * 0.02).collect();
        let expect: f32 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
        let got = dot(&a, &b);
        let rel = (got - expect).abs() / expect.abs().max(1.0);
        assert!(rel < 1e-5, "dot mismatch: {} vs {}", got, expect);
    }

    #[test]
    fn q8_block_dot_matches_scalar() {
        let qs: Vec<u8> = (0..32u8).map(|i| (i as i8).to_le_bytes()[0]).collect();
        let x: Vec<f32> = (0..32).map(|i| (i as f32 + 0.5) * 0.01).collect();
        let d = 0.25f32;
        let expect: f32 = (0..32).map(|j| d * (qs[j] as i8) as f32 * x[j]).sum();
        let got = q8_block_dot(d, &qs, &x);
        let rel = (got - expect).abs() / expect.abs().max(1e-6);
        assert!(rel < 1e-4, "q8 dot mismatch: {} vs {}", got, expect);
    }
}