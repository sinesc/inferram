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

/// Batched Q8_0 column: for one output column, add every block's contribution
/// to all `b` rows at once:
/// `acc[r] += sum_blk d_blk * sum_j q_blk[j] * x[r][blk*32 + j]`.
///
/// This is the batched twin of `q8_block_dot`, restructured for the case where
/// the same block serves many rows (prefill b=256, shared experts, attention
/// and GDN projections). Two changes:
///
/// - the block's 32 i8 weights are converted to f32 **once** and reused for
///   every row (the per-row version re-ran `_mm256_cvtepi8_epi32` +
///   `_mm256_cvtepi32_ps` + reload for each row: 16 of its ~20 uops);
/// - four independent row accumulator chains are interleaved, so the 4-deep
///   dependent-FMA chain is no longer latency-bound.
///
/// BIT-IDENTICAL to calling `q8_block_dot` per row: each row's sum is built
/// from the same four `_mm256_fmadd_ps` in the same chunk order, reduced by the
/// same `hsum256`, scaled by the same `d`, and accumulated into `acc[r]` in
/// ascending block order. Only *when* the shared conversion happens moved.
///
/// # Safety
/// Requires AVX2 + FMA (gate on `have_avx2()`). `w` must hold `n_in/32`
/// blocks of 34 bytes, `x` must hold `b` rows of stride `n_in` floats, and
/// `acc` must have at least `b` elements.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn q8_column_blocks(w: &[u8], x: &[f32], b: usize, n_in: usize, acc: &mut [f32]) {
    use std::arch::x86_64::*;
    let nb = n_in / 32;
    for blk in 0..nb {
        let src = &w[blk * 34..blk * 34 + 34];
        let d = crate::dequant::fp16_to_fp32(u16::from_le_bytes([src[0], src[1]]));
        // one i8 -> f32 conversion per weight, shared by all rows below
        let mut q = [_mm256_setzero_ps(); 4];
        for (c, wv) in q.iter_mut().enumerate() {
            let bytes = _mm_loadl_epi64(src.as_ptr().add(2 + c * 8) as *const __m128i);
            *wv = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(bytes));
        }
        let base = blk * 32;
        let mut r = 0usize;
        while r < b {
            let k = (b - r).min(4);
            let mut a = [_mm256_setzero_ps(); 4];
            for (j, av) in a.iter_mut().enumerate().take(k) {
                let xs = &x[(r + j) * n_in + base..(r + j) * n_in + base + 32];
                for (c, qv) in q.iter().enumerate() {
                    *av = _mm256_fmadd_ps(*qv, _mm256_loadu_ps(xs.as_ptr().add(c * 8)), *av);
                }
            }
            for j in 0..k {
                acc[r + j] += d * hsum256(a[j]);
            }
            r += k;
        }
    }
}

// ---- fast dequant paths (elementwise, BIT-IDENTICAL to dequant.rs) ----------------

/// f16 bits -> f32, BIT-IDENTICAL to `dequant::fp16_to_fp32` for every one of
/// the 65536 input patterns (exhaustively tested). Unlike the dot/quant paths
/// there is no summation here, so bit-identity is exact by construction: the
/// AVX2 kernel is pure bit arithmetic for normals/inf/NaN and the exact
/// `man * 2^-24` multiply for subnormals (mirroring the scalar branch).
#[inline]
pub fn fp16_to_fp32_slice(src: &[u16], out: &mut [f32]) {
    debug_assert_eq!(src.len(), out.len());
    if have_avx2() {
        // SAFETY: feature detected above.
        unsafe { fp16_to_fp32_slice_avx(src, out) }
    } else {
        for i in 0..src.len() {
            out[i] = crate::dequant::fp16_to_fp32(src[i]);
        }
    }
}

/// AVX2 f16->f32: 8 lanes at a time, branchless. Layout per lane (u32):
///   sign = (h & 0x8000) << 16
///   exp  = (h >> 10) & 0x1F, man = h & 0x3FF
///   exp in 1..=30 : bits = sign | ((exp + 112) << 23) | (man << 13)
///   exp == 31     : bits = sign | (255 << 23) | (man << 13)   (inf/NaN)
///   exp == 0      : bits = sign | float_bits(man * 2^-24)     (+/-0, subnormal)
#[target_feature(enable = "avx2,fma")]
unsafe fn fp16_to_fp32_slice_avx(src: &[u16], out: &mut [f32]) {
    use std::arch::x86_64::*;
    let n = src.len().min(out.len());
    let mut i = 0usize;
    let two_m24 = _mm256_set1_ps(f32::from_bits(0x3380_0000)); // 2^-24
    while i + 8 <= n {
        // 8 x u16 -> 8 x u32 (the 8-wide widen; cvtepu16 takes __m128i)
        let h = _mm256_cvtepu16_epi32(_mm_loadu_si128(src.as_ptr().add(i) as *const __m128i));
        let sign = _mm256_slli_epi32(_mm256_and_si256(h, _mm256_set1_epi32(0x8000)), 16);
        let exp = _mm256_and_si256(_mm256_srli_epi32(h, 10), _mm256_set1_epi32(0x1F));
        let man = _mm256_and_si256(h, _mm256_set1_epi32(0x3FF));
        // normal / inf / NaN path
        let e31 = _mm256_cmpeq_epi32(exp, _mm256_set1_epi32(31));
        let expf = _mm256_blendv_epi8(
            _mm256_add_epi32(exp, _mm256_set1_epi32(112)),
            _mm256_set1_epi32(255),
            e31,
        );
        let normal = _mm256_or_si256(
            _mm256_or_si256(sign, _mm256_slli_epi32(expf, 23)),
            _mm256_slli_epi32(man, 13),
        );
        // subnormal path: +/- (man * 2^-24); mag >= +0 so its sign bit is clear
        // and OR-ing the half's sign bit reproduces the scalar `-mag` branch
        let sub = _mm256_cmpeq_epi32(exp, _mm256_setzero_si256());
        let mag = _mm256_mul_ps(_mm256_cvtepi32_ps(man), two_m24);
        let subnormal = _mm256_or_si256(sign, _mm256_castps_si256(mag));
        let r = _mm256_blendv_epi8(normal, subnormal, sub);
        _mm256_storeu_ps(out.as_mut_ptr().add(i), _mm256_castsi256_ps(r));
        i += 8;
    }
    while i < n {
        out[i] = crate::dequant::fp16_to_fp32(src[i]);
        i += 1;
    }
}

/// Dequantise one block when a vectorised path exists, else report failure so
/// the caller falls back to `dequant::dequant_block`. Every operation mirrors
/// the scalar kernel's per-element arithmetic exactly (mul/sub stay separate
/// roundings - intrinsics never contract), so results are bit-identical.
///
/// Covers the expert-heavy formats: IQ4_XS (nibble -> kvalues_iq4nl via
/// pshufb LUT), Q4_K and Q5_K (nibble expansion with dmin subtraction).
pub fn dequant_block_fast(dtype: u32, src: &[u8], out: &mut [f32]) -> bool {
    if !have_avx2() {
        return false;
    }
    match dtype {
        23 => {
            // SAFETY: feature detected in have_avx2.
            unsafe { iq4_xs_avx(src, out) };
            true
        }
        12 => {
            unsafe { q4_k_avx(src, out) };
            true
        }
        13 => {
            unsafe { q5_k_avx(src, out) };
            true
        }
        _ => false,
    }
}

/// Widen the low 8 bytes of an `__m128i` (values 0..=255) into 8 f32 lanes.
/// The tempting `_mm_cvtepu8_epi32` is a TRAP: it takes `__m128i` but converts
/// only FOUR bytes to four dwords, silently half-filling the result (caught by
/// the bit-identity tests). Two-step widen via i16 is correct and cheap.
#[target_feature(enable = "avx2,fma,sse4.1")]
unsafe fn widen8_to_f32(bytes: std::arch::x86_64::__m128i) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let w = _mm_cvtepu8_epi16(bytes); // low 8 bytes -> 8 x i16
    let d = _mm256_cvtepi16_epi32(w); // 8 x i16 -> 8 x i32
    _mm256_cvtepi32_ps(d)
}

/// Signed counterpart of `widen8_to_f32`: low 8 bytes of an `__m128i`,
/// interpreted as signed i8, widened to 8 f32 lanes. The tempting
/// `_mm_cvtepi8_epi16` is the same FOUR-byte trap as its u8 cousin, so the
/// sign extension is done by hand: interleave with zeros into words, then
/// slli/srai by 8 within the 16-bit lanes.
#[target_feature(enable = "avx2,fma,sse4.1")]
unsafe fn widen8i_to_f32(bytes: std::arch::x86_64::__m128i) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let z = _mm_setzero_si128();
    // The data lives in the low 8 bytes. Interleaving zero FIRST puts each
    // byte in the HIGH half of its 16-bit word (word k = byte k << 8), so one
    // arithmetic >>8 sign-extends i8 -> i16 - for ALL EIGHT bytes at once.
    let w = _mm_unpacklo_epi8(z, bytes);
    let s = _mm_srai_epi16(w, 8);
    _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(s))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,sse4.1")]
unsafe fn iq4_xs_avx(src: &[u8], out: &mut [f32]) {
    use std::arch::x86_64::*;
    debug_assert_eq!(src.len(), 136);
    debug_assert_eq!(out.len(), 256);
    let d = crate::dequant::fp16_to_fp32(u16::from_le_bytes([src[0], src[1]]));
    let sh = u16::from_le_bytes([src[2], src[3]]) as u32;
    let sl = &src[4..8];
    let qs = &src[8..136];
    let mut lut = [0i8; 16];
    lut.copy_from_slice(&crate::dequant::KVALUES_IQ4NL);
    let lut_v = _mm_loadu_si128(lut.as_ptr() as *const __m128i);
    let low_mask = _mm_set1_epi8(0x0f);
    for ib in 0..8 {
        let ls = (((sl[ib >> 1] >> (4 * (ib & 1))) & 15) as i32)
            | ((((sh >> (2 * ib)) & 3) as i32) << 4);
        let dl = _mm256_set1_ps(d * ((ls - 32) as f32));
        // 16 qs bytes -> lo nibbles (16 outputs) then hi nibbles (16 outputs)
        for half in 0..2 {
            let v = _mm_loadu_si128(qs.as_ptr().add(16 * ib) as *const __m128i);
            let idx = if half == 0 {
                _mm_and_si128(v, low_mask)
            } else {
                _mm_and_si128(_mm_srli_epi16(v, 4), low_mask)
            };
            let looked = _mm_shuffle_epi8(lut_v, idx);
            // widen the 16 looked-up signed i8 lanes in two raw-byte halves
            // (widen8i_to_f32 expects BYTES, not pre-widened values) and
            // scale; scalar does dl * kvalue: one multiply rounding
            let mut lbytes = [0i8; 16];
            _mm_storeu_si128(lbytes.as_mut_ptr() as *mut __m128i, looked);
            let c0 = widen8i_to_f32(_mm_loadl_epi64(lbytes.as_ptr() as *const __m128i));
            let c1 = widen8i_to_f32(_mm_loadu_si128(lbytes.as_ptr().add(8) as *const __m128i));
            _mm256_storeu_ps(
                out.as_mut_ptr().add(32 * ib + 16 * half),
                _mm256_mul_ps(c0, dl),
            );
            _mm256_storeu_ps(
                out.as_mut_ptr().add(32 * ib + 16 * half + 8),
                _mm256_mul_ps(c1, dl),
            );
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,sse4.1")]
unsafe fn q4_k_avx(src: &[u8], out: &mut [f32]) {
    use std::arch::x86_64::*;
    debug_assert_eq!(src.len(), 144);
    debug_assert_eq!(out.len(), 256);
    let d = crate::dequant::fp16_to_fp32(u16::from_le_bytes([src[0], src[1]]));
    let dmin = crate::dequant::fp16_to_fp32(u16::from_le_bytes([src[2], src[3]]));
    let scales = &src[4..16];
    let qs = &src[16..144];
    let nib_mask = _mm_set1_epi8(0x0f);
    for g in 0..4 {
        let (sc0, m0) = crate::dequant::get_scale_min_k4(2 * g, scales);
        let (sc1, m1) = crate::dequant::get_scale_min_k4(2 * g + 1, scales);
        let d0 = _mm256_set1_ps(d * sc0 as f32);
        let n0 = _mm256_set1_ps(dmin * m0 as f32);
        let d1 = _mm256_set1_ps(d * sc1 as f32);
        let n1 = _mm256_set1_ps(dmin * m1 as f32);
        for c in 0..4 {
            let bytes = _mm_loadl_epi64(qs.as_ptr().add(32 * g + 8 * c) as *const __m128i);
            let lo = _mm_and_si128(bytes, nib_mask);
            // clear low nibbles first, THEN shift: a 16-bit-lane shift by 4 pulls
            // the neighbour's low bits into position, so the mask must come after
            let hi = _mm_and_si128(
                _mm_srli_epi16(_mm_and_si128(bytes, _mm_set1_epi8(0xf0u8 as i8)), 4),
                nib_mask,
            );
            // scalar mirrors: (d_h * q) - n_h, two separate roundings
            let lo_out = _mm256_sub_ps(_mm256_mul_ps(widen8_to_f32(lo), d0), n0);
            let hi_out = _mm256_sub_ps(_mm256_mul_ps(widen8_to_f32(hi), d1), n1);
            _mm256_storeu_ps(out.as_mut_ptr().add(64 * g + 8 * c), lo_out);
            _mm256_storeu_ps(out.as_mut_ptr().add(64 * g + 32 + 8 * c), hi_out);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,sse4.1")]
unsafe fn q5_k_avx(src: &[u8], out: &mut [f32]) {
    use std::arch::x86_64::*;
    debug_assert_eq!(src.len(), 176);
    debug_assert_eq!(out.len(), 256);
    let d = crate::dequant::fp16_to_fp32(u16::from_le_bytes([src[0], src[1]]));
    let dmin = crate::dequant::fp16_to_fp32(u16::from_le_bytes([src[2], src[3]]));
    let scales = &src[4..16];
    let qh = &src[16..48];
    let qs = &src[48..176];
    let nib_mask = _mm_set1_epi8(0x0f);
    for g in 0..4 {
        let (sc0, m0) = crate::dequant::get_scale_min_k4(2 * g, scales);
        let (sc1, m1) = crate::dequant::get_scale_min_k4(2 * g + 1, scales);
        let d0 = _mm256_set1_ps(d * sc0 as f32);
        let n0 = _mm256_set1_ps(dmin * m0 as f32);
        let d1 = _mm256_set1_ps(d * sc1 as f32);
        let n1 = _mm256_set1_ps(dmin * m1 as f32);
        for c in 0..4 {
            let bytes = _mm_loadl_epi64(qs.as_ptr().add(32 * g + 8 * c) as *const __m128i);
            // high bits: qh[l] bit 2g (lo half) / 2g+1 (hi half) -> nibble pos
            let mut bits_lo = 0u64;
            let mut bits_hi = 0u64;
            for k in 0..8 {
                let h = qh[8 * c + k];
                bits_lo |= (((h >> (2 * g)) & 1) as u64) << (4 + 8 * k);
                bits_hi |= (((h >> (2 * g + 1)) & 1) as u64) << (4 + 8 * k);
            }
            let lo = _mm_or_si128(
                _mm_and_si128(bytes, nib_mask),
                _mm_cvtsi64_si128(bits_lo as i64),
            );
            let hi = _mm_or_si128(
                _mm_and_si128(
                    _mm_srli_epi16(_mm_and_si128(bytes, _mm_set1_epi8(0xf0u8 as i8)), 4),
                    nib_mask,
                ),
                _mm_cvtsi64_si128(bits_hi as i64),
            );
            let lo_out = _mm256_sub_ps(_mm256_mul_ps(widen8_to_f32(lo), d0), n0);
            let hi_out = _mm256_sub_ps(_mm256_mul_ps(widen8_to_f32(hi), d1), n1);
            _mm256_storeu_ps(out.as_mut_ptr().add(64 * g + 8 * c), lo_out);
            _mm256_storeu_ps(out.as_mut_ptr().add(64 * g + 32 + 8 * c), hi_out);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fp16_slice_bit_identical_all_patterns() {
        // exhaustive: every u16 pattern must convert to the exact same f32
        // bits as the scalar reference, on whichever path is active
        let src: Vec<u16> = (0..=u16::MAX).collect();
        let mut out = vec![0.0f32; src.len()];
        fp16_to_fp32_slice(&src, &mut out);
        for (i, &o) in out.iter().enumerate() {
            let want = crate::dequant::fp16_to_fp32(i as u16);
            assert_eq!(
                o.to_bits(),
                want.to_bits(),
                "pattern {:#06x}: got bits {:#010x}, want {:#010x}",
                i,
                o.to_bits(),
                want.to_bits()
            );
        }
    }

    #[test]
    fn fp16_slice_scalar_path_matches() {
        // force the scalar fallback shape by using a short (non-multiple-of-8)
        // slice that exercises the tail loop, plus odd lengths
        for &n in &[1usize, 7, 9, 15, 16, 17, 100] {
            let src: Vec<u16> = (0..n as u16).map(|i| i.wrapping_mul(2719)).collect();
            let mut out = vec![0.0f32; n];
            fp16_to_fp32_slice(&src, &mut out);
            for i in 0..n {
                assert_eq!(
                    out[i].to_bits(),
                    crate::dequant::fp16_to_fp32(src[i]).to_bits()
                );
            }
        }
    }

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

#[cfg(test)]
mod fast_dequant_tests {
    use super::*;

    /// Build deterministic pseudo-random block bytes and require the AVX path
    /// to be BIT-IDENTICAL to the scalar dequantizer.
    fn check(dtype: u32, block_len: usize, elems: usize) {
        if !have_avx2() {
            return; // scalar fallback path covers this machine class
        }
        let mut src = vec![0u8; block_len];
        let mut state = 0x12345678u32;
        for b in src.iter_mut() {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            *b = (state >> 16) as u8;
        }
        // keep f16 scale fields in a sane range (avoid NaN/inf): force exponent bits moderate
        src[0] &= 0x7f;
        src[1] &= 0xdf; // exponent <= ~0x3B region... simple bias toward small values
        let mut a = vec![0.0f32; elems];
        let mut b = vec![0.0f32; elems];
        crate::dequant::dequant_block(dtype, &src, &mut a).expect("scalar");
        assert!(dequant_block_fast(dtype, &src, &mut b), "fast path missing");
        for i in 0..elems {
            debug_assert!(!a[i].is_nan());
            assert_eq!(
                a[i].to_bits(),
                b[i].to_bits(),
                "dtype {} elem {} differs: {} vs {}",
                dtype,
                i,
                a[i],
                b[i]
            );
        }
    }

    #[test]
    fn iq4_xs_bit_identical() {
        check(23, 136, 256);
    }

    #[test]
    fn q4_k_bit_identical() {
        check(12, 144, 256);
    }

    #[test]
    fn q5_k_bit_identical() {
        check(13, 176, 256);
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod widen_probe {
    #[test]
    fn all_eight_lanes() {
        use std::arch::x86_64::*;
        let data: [u8; 8] = [4, 5, 6, 7, 8, 9, 10, 11];
        let f = unsafe { probe(&data) };
        let mut out = [0.0f32; 8];
        unsafe { _mm256_storeu_ps(out.as_mut_ptr(), f) };
        assert_eq!(out, [4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0]);

        // signed variant probe (-128..127 range)
        let sdata: [i8; 8] = [-128, -1, 0, 1, 127, -64, 63, 100];
        let sf = unsafe { probe_signed(&sdata) };
        let mut sout = [0.0f32; 8];
        unsafe { _mm256_storeu_ps(sout.as_mut_ptr(), sf) };
        assert_eq!(sout, [-128.0, -1.0, 0.0, 1.0, 127.0, -64.0, 63.0, 100.0]);
    }

    #[target_feature(enable = "avx2,fma,sse4.1")]
    unsafe fn probe_signed(data: &[i8; 8]) -> std::arch::x86_64::__m256 {
        use std::arch::x86_64::*;
        let v = _mm_loadl_epi64(data.as_ptr() as *const __m128i);
        super::widen8i_to_f32(v)
    }

    #[target_feature(enable = "avx2,fma,sse4.1")]
    unsafe fn probe(data: &[u8; 8]) -> std::arch::x86_64::__m256 {
        use std::arch::x86_64::*;
        let v = _mm_loadl_epi64(data.as_ptr() as *const __m128i);
        super::widen8_to_f32(v)
    }
}
