//! Scalar f32 dequantizers for the GGUF block formats.
//!
//! Ported function-by-function from Strata's `engine/include/strata/artifact/dequant.hpp`
//! (which documents its own source as the block-format tables of FORMAT-SPEC.md). The
//! rounding rule there matters and is preserved here: each operator rounds to f32 on
//! its own, left to right, and no product may be fused into a following add/subtract.
//! Rust does not contract mul+add into an FMA without opt-in fast-math, so writing the
//! operations in the same order as the C++ reproduces the reference bit for bit.
//!
//! Formats: F32/F16/BF16 (elementwise), Q8_0, Q4_0, Q5_0, Q5_1, Q2_K, Q3_K, Q4_K,
//! Q5_K, Q6_K, IQ4_NL, IQ4_XS. The type ids are this artifact family's enum (see
//! `crate::gguf::type_name`), not upstream llama.cpp's.

/// The 4-bit non-linear codebook of IQ4_NL / IQ4_XS.
pub const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

fn read_u16(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}

fn read_u32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

/// IEEE binary16 -> binary32. Exact for every finite half; subnormal halves stay
/// subnormal-derived (never flushed); infinities map to infinities; a NaN keeps its
/// payload shifted left by 13.
pub fn fp16_to_fp32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp5 = (h >> 10) & 0x1F;
    let man = h & 0x3FF;
    if exp5 == 0x1F {
        f32::from_bits(sign | 0x7F80_0000 | ((man as u32) << 13))
    } else if exp5 == 0 {
        // a subnormal half is man * 2^-24: man (< 1024) is exact in f32 and a
        // power-of-two scale is exact
        let mag = (man as f32) * f32::from_bits(0x3380_0000); // 2^-24
        if sign != 0 {
            -mag
        } else {
            mag
        }
    } else {
        f32::from_bits(sign | (((exp5 as u32) + 112) << 23) | ((man as u32) << 13))
    }
}

/// bfloat16 -> binary32: the 16 bits become the high half of the float.
pub fn bf16_to_fp32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// binary32 -> IEEE binary16, round-to-nearest-even (the standard conversion;
/// same rounding llama.cpp's fp16 KV cache uses). Values beyond the half range
/// saturate to +/-inf; NaN maps to a quiet NaN.
pub fn fp32_to_fp16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let man = bits & 0x007F_FFFF;
    if exp == 0xFF {
        // inf / nan
        return sign | 0x7C00 | if man != 0 { 0x0200 } else { 0 };
    }
    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7C00; // overflow -> inf
    }
    if unbiased >= -14 {
        // normal half: 10-bit mantissa, round-to-nearest-even
        let mut m = man >> 13;
        let rem = man & 0x1FFF;
        if rem > 0x1000 || (rem == 0x1000 && (m & 1) != 0) {
            m += 1;
            if m == 0x400 {
                // mantissa overflow carries into the exponent; do the math in
                // i32 - `unbiased` can be negative here (e.g. -14 rounding up)
                // and `as u32` would wrap
                return sign | (((unbiased + 1 + 15) as u16) << 10);
            }
        }
        return sign | (((unbiased + 15) as u16) << 10) | (m as u16);
    }
    // Subnormal half: magnitude < 2^-14, i.e. f32 exponent field exp <= 112.
    // The value with its implicit 1 is full * 2^(exp-150); a half subnormal
    // step is 2^-24, so m = full * 2^(exp-126) = full >> (126 - exp).
    if exp <= 112 {
        if exp == 0 {
            return sign; // f32 subnormal: far below half range -> +/-0
        }
        let shift = (126 - exp) as u32; // 14..=125
        let full = man | 0x0080_0000;
        if shift >= 25 {
            // magnitude <= ~1.5 * 2^-24: rounds to 0 or one subnormal step
            let half_bit = if shift == 25 { 1u32 << 24 } else { u32::MAX };
            // full < 2^24 always; for shift > 25 the value is < 2^-24 * (full/2^24)
            // and full/2^24 < 2, so only shift == 25 can reach the halfway point
            let m = if shift == 25 && full >= half_bit {
                1
            } else {
                0
            };
            return sign | m;
        }
        let mut m = full >> shift;
        let rem_mask = (1u32 << shift) - 1;
        let rem = full & rem_mask;
        let half_bit = 1u32 << (shift - 1);
        if rem > half_bit || (rem == half_bit && (m & 1) != 0) {
            m += 1;
        }
        return sign | (m as u16 & 0x03FF);
    }
    sign // unreachable for finite inputs; kept for exhaustiveness
}

#[cfg(test)]
mod fp16_roundtrip_tests {
    use super::*;

    #[test]
    fn roundtrip_exactly_representable() {
        for &v in &[
            0.0f32,
            1.0,
            -1.0,
            0.5,
            -0.25,
            3.140625,
            65504.0,
            1.0f32 / 16384.0, // 2^-14, exact
            1024.0,
            5.9604645e-8,
            -5.9604645e-8,
        ] {
            let h = fp32_to_fp16(v);
            let back = fp16_to_fp32(h);
            assert_eq!(back, v, "roundtrip {} -> {:04x} -> {}", v, h, back);
        }
    }

    #[test]
    fn nearest_for_inbetween() {
        // 1e-5 is not representable: 1e-5 * 2^24 = 167.8 -> m = 168 = 0xA8
        let h = fp32_to_fp16(1.0e-5f32);
        assert_eq!(h, 0x00A8);
        assert!((fp16_to_fp32(h) - 1e-5).abs() < 1e-7);
        // 0.1 = 1.6 * 2^-4: m = round(0.6*1024) = 614 -> 0x2E66
        let h = fp32_to_fp16(0.1f32);
        assert_eq!(h, 0x2E66);
        assert!((fp16_to_fp32(h) - 0.1).abs() < 1e-4);
        // -2.5e-4: nearest is m=25 (error 1.0e-7 vs m=24's 1.4e-7)
        let h = fp32_to_fp16(-2.5e-4f32);
        assert_eq!(h, 0x8C19);
    }

    #[test]
    fn special_values() {
        assert_eq!(fp32_to_fp16(f32::INFINITY), 0x7C00);
        assert_eq!(fp32_to_fp16(f32::NEG_INFINITY), 0xFC00);
        assert_eq!(fp32_to_fp16(70000.0), 0x7C00); // saturates
        assert_eq!(fp16_to_fp32(fp32_to_fp16(-0.0)), -0.0f32);
        // smallest subnormal
        assert_eq!(fp32_to_fp16(5.9604645e-8), 0x0001);
        assert_eq!(fp16_to_fp32(0x0001), 5.9604645e-8f32); // smallest subnormal
        assert_eq!(fp16_to_fp32(0x0400), 1.0f32 / 16384.0); // smallest normal 2^-14
    }

    #[test]
    fn round_to_nearest_even() {
        // exactly between two halves: ties to even mantissa
        let h = fp32_to_fp16(1.0 + 1.0 / 2048.0); // between 1.0 (m=0) and next (m=1)
        assert_eq!(h, 0x3C00, "tie should round to even mantissa");
        let h2 = fp32_to_fp16(1.0 + 3.0 * 1.0 / 2048.0); // 1.5 ulp: tie -> even m=2
        assert_eq!(h2, 0x3C02);
        let h3 = fp32_to_fp16(1.0 + 1.0 * 1.0 / 2048.0); // 0.5 ulp: tie -> even m=0
        assert_eq!(h3, 0x3C00);
    }
}

/// The 6-bit scale d and 6-bit minimum m of sub-block j (0..7) of a Q4_K / Q5_K block.
pub(crate) fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 15) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

// ---- 32 / 64-element block formats -------------------------------------------------

/// Q8_0: 32 elements, 34 bytes: d (half), qs[32] int8.
fn dequant_q8_0(b: &[u8], out: &mut [f32]) {
    debug_assert_eq!(b.len(), 34);
    debug_assert_eq!(out.len(), 32);
    let d = fp16_to_fp32(read_u16(b, 0));
    for j in 0..32 {
        out[j] = (b[2 + j] as i8) as f32 * d;
    }
}

/// Q4_0: 32 elements, 18 bytes: d, qs[16]; low nibble of qs[j] is element j, high
/// nibble element j + 16.
fn dequant_q4_0(b: &[u8], out: &mut [f32]) {
    debug_assert_eq!(b.len(), 18);
    debug_assert_eq!(out.len(), 32);
    let d = fp16_to_fp32(read_u16(b, 0));
    for j in 0..16 {
        out[j] = (((b[2 + j] & 15) as i32) - 8) as f32 * d;
        out[j + 16] = (((b[2 + j] >> 4) as i32) - 8) as f32 * d;
    }
}

/// Q5_0: 32 elements, 22 bytes: d, qh[4] (32 fifth bits, bit i for element i), qs[16].
fn dequant_q5_0(b: &[u8], out: &mut [f32]) {
    debug_assert_eq!(b.len(), 22);
    debug_assert_eq!(out.len(), 32);
    let d = fp16_to_fp32(read_u16(b, 0));
    let qh = read_u32(b, 2);
    for j in 0..16 {
        let lo = ((b[6 + j] & 15) as i32) | (((qh >> j) & 1) as i32) << 4;
        let hi = ((b[6 + j] >> 4) as i32) | (((qh >> (j + 16)) & 1) as i32) << 4;
        out[j] = (lo - 16) as f32 * d;
        out[j + 16] = (hi - 16) as f32 * d;
    }
}

/// Q5_1: 32 elements, 24 bytes: d, m (halves), qh[4], qs[16].
/// y = q5 * d + m (product first, then the sum: the two roundings stay separate).
fn dequant_q5_1(b: &[u8], out: &mut [f32]) {
    debug_assert_eq!(b.len(), 24);
    debug_assert_eq!(out.len(), 32);
    let d = fp16_to_fp32(read_u16(b, 0));
    let m = fp16_to_fp32(read_u16(b, 2));
    let qh = read_u32(b, 4);
    for j in 0..16 {
        let lo = ((b[8 + j] & 15) as i32) | (((qh >> j) & 1) as i32) << 4;
        let hi = ((b[8 + j] >> 4) as i32) | (((qh >> (j + 16)) & 1) as i32) << 4;
        let pl = (lo as f32) * d;
        let ph = (hi as f32) * d;
        out[j] = pl + m;
        out[j + 16] = ph + m;
    }
}

/// Q2_K: 64 elements, 18 bytes: d (half), qs[16] with four 2-bit codes per byte,
/// first code in the low bits. A code c stands for c - 1.
fn dequant_q2_k(b: &[u8], out: &mut [f32]) {
    debug_assert_eq!(b.len(), 18);
    debug_assert_eq!(out.len(), 64);
    let d = fp16_to_fp32(read_u16(b, 0));
    for j in 0..64 {
        let c = ((b[2 + (j >> 2)] >> (2 * (j & 3))) & 3) as i32;
        out[j] = (c - 1) as f32 * d;
    }
}

/// IQ4_NL: 32 elements, 18 bytes: d, qs[16]; y = d * kvalues_iq4nl[nibble].
fn dequant_iq4_nl(b: &[u8], out: &mut [f32]) {
    debug_assert_eq!(b.len(), 18);
    debug_assert_eq!(out.len(), 32);
    let d = fp16_to_fp32(read_u16(b, 0));
    for j in 0..16 {
        out[j] = d * KVALUES_IQ4NL[(b[2 + j] & 15) as usize] as f32;
        out[j + 16] = d * KVALUES_IQ4NL[(b[2 + j] >> 4) as usize] as f32;
    }
}

// ---- 256-element K-quants ----------------------------------------------------------------

/// Q6_K: 210 bytes: ql[128], qh[64], scales[16] int8, d (half).
/// y = (d * scale) * q, q = (low4 + 16*high2) - 32.
fn dequant_q6_k(b: &[u8], out: &mut [f32]) {
    debug_assert_eq!(b.len(), 210);
    debug_assert_eq!(out.len(), 256);
    let d = fp16_to_fp32(read_u16(b, 208));
    for n in 0..2 {
        for l in 0..32 {
            let h = b[128 + 32 * n + l];
            let a = b[64 * n + l];
            let c = b[64 * n + 32 + l];
            let q0 = (((a & 15) | ((h & 3) << 4)) as i32) - 32;
            let q1 = (((c & 15) | (((h >> 2) & 3) << 4)) as i32) - 32;
            let q2 = (((a >> 4) | (((h >> 4) & 3) << 4)) as i32) - 32;
            let q3 = (((c >> 4) | (((h >> 6) & 3) << 4)) as i32) - 32;
            let s = 8 * n + (l >> 4);
            let o = 128 * n + l;
            out[o] = (d * b[192 + s] as i8 as f32) * q0 as f32;
            out[o + 32] = (d * b[192 + s + 2] as i8 as f32) * q1 as f32;
            out[o + 64] = (d * b[192 + s + 4] as i8 as f32) * q2 as f32;
            out[o + 96] = (d * b[192 + s + 6] as i8 as f32) * q3 as f32;
        }
    }
}

/// Q4_K: 144 bytes: d, dmin, scales[12], qs[128]. y = ((d * sc) * q) - (dmin * m).
fn dequant_q4_k(b: &[u8], out: &mut [f32]) {
    debug_assert_eq!(b.len(), 144);
    debug_assert_eq!(out.len(), 256);
    let d = fp16_to_fp32(read_u16(b, 0));
    let dmin = fp16_to_fp32(read_u16(b, 2));
    let scales = &b[4..16];
    let qs = &b[16..144];
    for g in 0..4 {
        let (sc0, m0) = get_scale_min_k4(2 * g, scales);
        let (sc1, m1) = get_scale_min_k4(2 * g + 1, scales);
        let d0 = d * sc0 as f32;
        let n0 = dmin * m0 as f32;
        let d1 = d * sc1 as f32;
        let n1 = dmin * m1 as f32;
        for l in 0..32 {
            let byte = qs[32 * g + l];
            let lo = d0 * (byte & 15) as f32;
            let hi = d1 * (byte >> 4) as f32;
            out[64 * g + l] = lo - n0;
            out[64 * g + 32 + l] = hi - n1;
        }
    }
}

/// Q5_K: 176 bytes: d, dmin, scales[12], qh[32], qs[128].
/// q = nibble + 16 * (bit j of qh[l]).
fn dequant_q5_k(b: &[u8], out: &mut [f32]) {
    debug_assert_eq!(b.len(), 176);
    debug_assert_eq!(out.len(), 256);
    let d = fp16_to_fp32(read_u16(b, 0));
    let dmin = fp16_to_fp32(read_u16(b, 2));
    let scales = &b[4..16];
    let qh = &b[16..48];
    let qs = &b[48..176];
    for g in 0..4 {
        let (sc0, m0) = get_scale_min_k4(2 * g, scales);
        let (sc1, m1) = get_scale_min_k4(2 * g + 1, scales);
        let d0 = d * sc0 as f32;
        let n0 = dmin * m0 as f32;
        let d1 = d * sc1 as f32;
        let n1 = dmin * m1 as f32;
        for l in 0..32 {
            let byte = qs[32 * g + l];
            let q0 = ((byte & 15) as i32) | ((((qh[l] >> (2 * g)) & 1) as i32) << 4);
            let q1 = ((byte >> 4) as i32) | ((((qh[l] >> (2 * g + 1)) & 1) as i32) << 4);
            let lo = d0 * q0 as f32;
            let hi = d1 * q1 as f32;
            out[64 * g + l] = lo - n0;
            out[64 * g + 32 + l] = hi - n1;
        }
    }
}

/// Q3_K: 110 bytes: hmask[32], qs[64], scales[12], d (half, may be negative).
/// y = (d * (u_t - 32)) * q, q = lo if the element's hmask bit is set else lo - 4.
fn dequant_q3_k(b: &[u8], out: &mut [f32]) {
    debug_assert_eq!(b.len(), 110);
    debug_assert_eq!(out.len(), 256);
    let hmask = &b[0..32];
    let qs = &b[32..96];
    let sc = &b[96..108];
    let d = fp16_to_fp32(read_u16(b, 108));
    let mut u = [0i32; 16];
    for t in 0..16 {
        let low4 = if t < 8 {
            (sc[t] & 15) as i32
        } else {
            (sc[t - 8] >> 4) as i32
        };
        let high2 = ((sc[8 + (t & 3)] >> (2 * (t >> 2))) & 3) as i32;
        u[t] = low4 + 16 * high2;
    }
    for h in 0..2 {
        for s in 0..4 {
            for l in 0..32 {
                let e = 128 * h + 32 * s + l;
                let lo = ((qs[32 * h + l] >> (2 * s)) & 3) as i32;
                let hb = ((hmask[l] >> (4 * h + s)) & 1) != 0;
                let q = if hb { lo } else { lo - 4 };
                let dl = d * ((u[e >> 4] - 32) as f32);
                out[e] = dl * q as f32;
            }
        }
    }
}

/// IQ4_XS: 136 bytes: d, scales_h (u16), scales_l[4], qs[128].
/// y = (d * (ls - 32)) * kvalue.
fn dequant_iq4_xs(b: &[u8], out: &mut [f32]) {
    debug_assert_eq!(b.len(), 136);
    debug_assert_eq!(out.len(), 256);
    let d = fp16_to_fp32(read_u16(b, 0));
    let sh = read_u16(b, 2);
    let sl = &b[4..8];
    let qs = &b[8..136];
    for ib in 0..8 {
        let ls = (((sl[ib >> 1] >> (4 * (ib & 1))) & 15) as i32)
            | ((((sh >> (2 * ib)) & 3) as i32) << 4);
        let dl = d * ((ls - 32) as f32);
        for j in 0..16 {
            let q = qs[16 * ib + j];
            out[32 * ib + j] = dl * KVALUES_IQ4NL[(q & 15) as usize] as f32;
            out[32 * ib + 16 + j] = dl * KVALUES_IQ4NL[(q >> 4) as usize] as f32;
        }
    }
}

// ---- public API ---------------------------------------------------------------------

/// Dequantize ONE block of a block-format dtype. `src` must be exactly the block's
/// byte size, `out` exactly the block's element count. Elementwise types (F32/F16/BF16)
/// are not block formats and return an error here.
pub fn dequant_block(dtype: u32, src: &[u8], out: &mut [f32]) -> Result<(), &'static str> {
    let (elems, bytes) = crate::gguf::block_geometry(dtype).ok_or("unknown dtype")?;
    // elementwise types are handled by dequant_tensor only
    if matches!(dtype, 0 | 1 | 30) {
        return Err("elementwise dtype (use dequant_tensor)");
    }
    if src.len() != bytes as usize {
        return Err("block byte length mismatch");
    }
    if out.len() != elems as usize {
        return Err("block element count mismatch");
    }
    match dtype {
        2 => dequant_q4_0(src, out),
        6 => dequant_q5_0(src, out),
        7 => dequant_q5_1(src, out),
        8 => dequant_q8_0(src, out),
        10 => dequant_q2_k(src, out),
        11 => dequant_q3_k(src, out),
        12 => dequant_q4_k(src, out),
        13 => dequant_q5_k(src, out),
        14 => dequant_q6_k(src, out),
        20 => dequant_iq4_nl(src, out),
        23 => dequant_iq4_xs(src, out),
        _ => return Err("dtype has no dequantizer"),
    }
    Ok(())
}

/// Dequantize a whole tensor payload into `out` (one f32 per element, element order).
pub fn dequant_tensor(dtype: u32, src: &[u8], out: &mut [f32]) -> Result<(), &'static str> {
    match dtype {
        0 => {
            if src.len() != out.len() * 4 {
                return Err("F32 byte length mismatch");
            }
            for (o, c) in out.iter_mut().zip(src.as_chunks::<4>().0) {
                *o = f32::from_le_bytes(*c);
            }
        }
        1 => {
            if src.len() != out.len() * 2 {
                return Err("F16 byte length mismatch");
            }
            for (o, c) in out.iter_mut().zip(src.as_chunks::<2>().0) {
                *o = fp16_to_fp32(u16::from_le_bytes(*c));
            }
        }
        30 => {
            if src.len() != out.len() * 2 {
                return Err("BF16 byte length mismatch");
            }
            for (o, c) in out.iter_mut().zip(src.as_chunks::<2>().0) {
                *o = bf16_to_fp32(u16::from_le_bytes(*c));
            }
        }
        _ => {
            let (elems, bytes) = crate::gguf::block_geometry(dtype).ok_or("unknown dtype")?;
            let n = out.len();
            if !n.is_multiple_of(elems as usize) {
                return Err("output length not a multiple of the block size");
            }
            if src.len() != n / elems as usize * bytes as usize {
                return Err("source byte length mismatch");
            }
            for (i, chunk) in src.chunks(bytes as usize).enumerate() {
                dequant_block(
                    dtype,
                    chunk,
                    &mut out[i * elems as usize..(i + 1) * elems as usize],
                )?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    // ---- scalar conversions ----------------------------------------------------------

    #[test]
    fn fp16_known_values() {
        // exact checks on powers of two and specials
        assert_eq!(fp16_to_fp32(0x3C00), 1.0); // exp5=15 -> 2^0
        assert_eq!(fp16_to_fp32(0xC000), -2.0); // sign + exp5=16 -> -2^1
        assert_eq!(fp16_to_fp32(0x6400), 1024.0); // exp5=25 -> 2^10
        assert_eq!(fp16_to_fp32(0x2000), 2.0f32.powi(-7)); // exp5=8 -> 2^-7
        assert_eq!(fp16_to_fp32(0x7C00), f32::INFINITY);
        assert_eq!(fp16_to_fp32(0x0001), 2.0f32.powi(-24)); // smallest subnormal
        assert_eq!(fp16_to_fp32(0x0000), 0.0);
        assert!(fp16_to_fp32(0x8000) == 0.0 && fp16_to_fp32(0x8000).is_sign_negative());
    }

    #[test]
    fn fp16_subnormal_and_nan() {
        // subnormal: man * 2^-24 (never flushed)
        assert_eq!(fp16_to_fp32(0x03FF), 1023.0 * 2.0f32.powi(-24));
        assert_eq!(fp16_to_fp32(0x8001), -(1.0 * 2.0f32.powi(-24)));
        // NaN payload preserved, shifted left by 13
        let n = fp16_to_fp32(0x7E00); // exp5=31, man=0x200
        assert!(n.is_nan());
        assert_eq!(n.to_bits(), 0x7FC0_0000);
    }

    #[test]
    fn bf16_known_values() {
        assert_eq!(bf16_to_fp32(0x3F80), 1.0);
        assert_eq!(bf16_to_fp32(0xC000), -2.0);
        assert_eq!(bf16_to_fp32(0x0000), 0.0);
    }

    // ---- synthetic block round-trips ---------------------------------------------------

    /// Build a Q8_0 block: d = 0.5 (fp16 0x3800), qs = [1, -1, 127, -128, ...].
    #[test]
    fn q8_0_block() {
        let mut b = vec![0u8; 34];
        b[0..2].copy_from_slice(&0x3800u16.to_le_bytes()); // d = 0.5
        b[2] = 1;
        b[3] = (-1i8) as u8;
        b[4] = 127;
        b[5] = (-128i8) as u8;
        let mut out = [0f32; 32];
        dequant_q8_0(&b, &mut out);
        assert_eq!(out[0], 0.5);
        assert_eq!(out[1], -0.5);
        assert_eq!(out[2], 63.5);
        assert_eq!(out[3], -64.0);
        assert_eq!(out[31], 0.0);
    }

    /// Build a Q4_K block with known scales and verify the min-offset arithmetic.
    #[test]
    fn q4_k_block() {
        let mut b = vec![0u8; 144];
        // d = 1.0 (0x3C00), dmin = 0.5 (0x3800)
        b[0..2].copy_from_slice(&0x3C00u16.to_le_bytes());
        b[2..4].copy_from_slice(&0x3800u16.to_le_bytes());
        // scales[12]: sub-block 0: d=16, m=8 (q[0]=16, q[4]=8); all others 0
        b[4] = 16;
        b[8] = 8;
        // qs: sub-block 0 first byte: low nibble 3, high nibble 5
        b[16] = 0x53;
        let mut out = [0f32; 256];
        dequant_q4_k(&b, &mut out);
        // sub-block 0: d0 = 1.0*16 = 16, n0 = 0.5*8 = 4
        // out[0]  = d0 * 3  - n0 = 48 - 4 = 44
        // out[32] = d1 * 5  - n1, but sub-block 1 has sc=0, m=0 -> d1 = 0, n1 = 0 -> 0
        assert_eq!(out[0], 44.0);
        assert_eq!(out[32], 0.0);
        // out[64..] belongs to sub-block 2 (qs zero, scales zero) -> 0
        assert_eq!(out[64], 0.0);
    }

    /// Q6_K: verify the interleaved output layout (o[0], o[32], o[64], o[96] pattern).
    #[test]
    fn q6_k_block_layout() {
        let mut b = vec![0u8; 210];
        // d = 1.0
        b[208..210].copy_from_slice(&0x3C00u16.to_le_bytes());
        // scales[16] at b+192: make scale[0] = 1, scale[2] = 2, others 0
        b[192] = 1;
        b[194] = 2;
        // ql[0] = 0x20 (low nibble 0, high nibble 2), ql[32] = 0x00
        // qh[0] = 0b01 (bits 0-1 = 1)
        b[0] = 0x20;
        b[128] = 0b01;
        let mut out = [0f32; 256];
        dequant_q6_k(&b, &mut out);
        // element 0: n=0, l=0: a=ql[0]=0x20, c=ql[32]=0, h=qh[0]=1
        // q0 = (0x20 & 15) | ((1>>0 & 3) << 4) = 0 | 16 = 16 -> 16 - 32 = -16
        // s = 0, scale[0] = 1 -> out[0] = (1.0 * 1) * (-16) = -16
        assert_eq!(out[0], -16.0);
        // element 32: q1 from c=ql[32]=0, h bits 2-3 = 0 -> q = 0 - 32 = -32, scale[2] = 2 -> -64
        assert_eq!(out[32], -64.0);
        // element 64: q2 from a>>4 = 2, h bits 4-5 = 0 -> 2 - 32 = -30, scale[4] = 0 -> 0
        assert_eq!(out[64], 0.0);
    }

    /// IQ4_XS: verify the 6-bit scale reconstruction (4 low bits from scales_l,
    /// 2 high bits from scales_h).
    #[test]
    fn iq4_xs_block() {
        let mut b = vec![0u8; 136];
        // d = 1.0
        b[0..2].copy_from_slice(&0x3C00u16.to_le_bytes());
        // scales_l[0] = 0x32 -> ib 0: low4 = 2; scales_h bit 0-1 = 1 -> ls = 2 | (1 << 4) = 18
        b[4] = 0x32;
        b[2..4].copy_from_slice(&0x0001u16.to_le_bytes()); // sh: bits 0-1 = 1
                                                           // qs[0] = 0x1E -> low nibble 14 -> kvalues[14] = 89; high nibble 1 -> kvalues[1] = -104
        b[8] = 0x1E;
        let mut out = [0f32; 256];
        dequant_iq4_xs(&b, &mut out);
        // dl = 1.0 * (18 - 32) = -14
        // out[0]  = -14 * 89  = -1246
        // out[16] = -14 * -104 = 1456
        assert_eq!(out[0], -14.0 * 89.0);
        assert_eq!(out[16], -14.0 * -104.0);
    }

    #[test]
    fn q5_k_block_bit5() {
        let mut b = vec![0u8; 176];
        b[0..2].copy_from_slice(&0x3C00u16.to_le_bytes()); // d = 1.0
        b[2..4].copy_from_slice(&0x0000u16.to_le_bytes()); // dmin = 0
                                                           // sub-block 0: sc = 1 (q[0] = 1), m = 0
        b[4] = 1;
        // qs[0] = 0x0A -> low nibble 10, high nibble 0
        b[48] = 0x0A;
        // qh[0] bit 0 = 1 -> element's 5th bit for sub-block 0 (g=0, bit 2*g = 0)
        b[16] = 0b01;
        let mut out = [0f32; 256];
        dequant_q5_k(&b, &mut out);
        // q0 = 10 | (1 << 4) = 26; out[0] = (1.0 * 1) * 26 - 0 = 26
        assert_eq!(out[0], 26.0);
        // q1 = 0 | (bit 1 of qh[0] = 0) << 4 = 0; out[32] = 0
        assert_eq!(out[32], 0.0);
    }

    #[test]
    fn dequant_block_length_checks() {
        let mut out = [0f32; 32];
        assert!(dequant_block(8, &[0u8; 33], &mut out).is_err()); // wrong byte count
        assert!(dequant_block(8, &[0u8; 34], &mut out[..31]).is_err()); // wrong elem count
        assert!(dequant_block(99, &[0u8; 34], &mut out).is_err()); // unknown dtype
        assert!(dequant_block(0, &[0u8; 4], &mut out).is_err()); // elementwise
    }

    #[test]
    fn dequant_tensor_f32_and_block() {
        // F32
        let src = 1.5f32
            .to_le_bytes()
            .into_iter()
            .chain(2.5f32.to_le_bytes())
            .collect::<Vec<u8>>();
        let mut out = [0f32; 2];
        dequant_tensor(0, &src, &mut out).unwrap();
        assert_eq!(out, [1.5, 2.5]);
        // Q8_0 whole tensor: two blocks
        let mut b = vec![0u8; 68];
        b[0..2].copy_from_slice(&0x3C00u16.to_le_bytes()); // block 1: d = 1.0
        b[2] = 7;
        b[34..36].copy_from_slice(&0x3C00u16.to_le_bytes()); // block 2: d = 1.0
        b[36] = (-3i8) as u8;
        let mut out = [0f32; 64];
        dequant_tensor(8, &b, &mut out).unwrap();
        assert_eq!(out[0], 7.0);
        assert_eq!(out[32], -3.0);
        assert!(dequant_tensor(8, &b[..67], &mut out).is_err()); // truncated
    }
}

#[cfg(test)]
mod fp16_fuzz {
    use super::*;
    #[test]
    fn no_panics_over_f32_range() {
        // sweep exponent/mantissa space including rounding-carry edges
        let mut state = 0x243F6A88u32;
        for _ in 0..2_000_000 {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            let v = f32::from_bits(state);
            let h = fp32_to_fp16(v);
            let _ = fp16_to_fp32(h);
        }
        // explicit carry edges: just below powers of two with max mantissas
        for exp in 113..=142u32 {
            let bits = (exp << 23) | 0x007F_FFFF;
            let _ = fp32_to_fp16(f32::from_bits(bits));
        }
    }
}
