# Vectorized q8 gemv + output head plan (NVIDIA backend, P5c)

## Goal

Cut `q8_gemv` - now the dominant GPU cost - toward its bandwidth floor.
nsys (post-P5b, 36 steps): `q8_gemv` is **66% of GPU time, ~30 ms/step**,
with the output head a single ~7.4 ms instance (gridX 31040). Target:
q8_gemv well under 15 ms/step and bench >= 15 tok/s (from 12.21).

Honest scope: this is one chunk of the road to ~90-100 tok/s. A large part
of the remaining time is GPU idle (~45% on a cold profile) and the ~553
q8_gemv launches/token, both addressed by CUDA graphs (P5d), not here.

## Problem

`q8_gemv` (nv-kernels/src/lib.rs) is one warp per output row; each lane
strides Q8_0 super-blocks (`b = lane; b += 32`). A super-block is 34 bytes:
`[scale_lo, scale_hi (f16), q0..q31 (i8)]`. The payload is read with **32
scalar byte loads** (`w[off + 2 + j]`) plus a 2-byte scale - high
instruction count and latency for a bandwidth-bound kernel.

The 12 GPU call sites (shared experts, hc mixers, `ssm_out`, qkv, output
head, ...) all share this kernel, so one fix lifts all of them. The output
head (`output.weight` Q8_0 [248320, 2048], ~540 MB/token) is the single
biggest instance and the clearest win.

Two obstacles:

1. **Misalignment**: the payload starts at `off + 2`; with the 34-byte
   stride, `off + 2` is only 2-byte aligned (4-aligned for half the
   super-blocks), so clean `u32`/`u64` slice loads are not directly valid.
2. **cuda-oxide has no wide-load helpers** (no `read_unaligned`, no
   `read_u32_le`); nv-kernels currently uses only scalar byte loads. The
   proven primitive is `core::slice::from_raw_parts` to an *aligned* slice
   (used by the P5b expert-table indirection).

## Step 0 - wide-load spike (~30 min, do first)

Compile a tiny device kernel that loads 4 bytes at a misaligned offset two
ways and check both lower + run correctly:

- (a) `unsafe { (w.as_ptr().add(off) as *const u32).read_unaligned() }`
- (b) `core::slice::from_raw_parts(w.as_ptr() as *const u32, n)` indexed at
    an aligned offset (the proven pattern).

Outcome decides the approach below. (b) is already proven by P5b; (a) is
the unknown.

## Approach A - in-place unaligned vector loads (minimal)

If spike (a) works: keep the 34-byte layout and one-warp-per-row structure,
replace the 32 scalar payload loads with 8 `u32` `read_unaligned` loads.
Add a local `read_u32_unaligned`-style helper or inline it:

```rust
// 32-byte payload at off + 2 as 8 unaligned u32 words
let base = off + 2;
let mut wj = 0;
while wj < 8 {
    let word =
        unsafe { (w.as_ptr().add(base + 4 * wj) as *const u32).read_unaligned() };
    let xb = b * 32 + 4 * wj;
    let mut k = 0;
    while k < 4 {
        let q = ((word >> (8 * k)) & 0xFF) as u8 as i8 as f32; // sign-extend
        acc += q * d * x[xb + k];
        k += 1;
    }
    wj += 1;
}
```

The scale stays a 2-byte load (`cvt_f32_f16x2_lo`). FMA count is unchanged
(32/super-block); loads drop 32 -> 8. No layout, upload, launcher, or test
changes. Risk: misaligned `read_unaligned` may split into two memory
transactions, muting the gain.

## Approach B - repack to 36-byte aligned super-blocks (robust fallback)

If spike (a) fails, or A's measured gain is short of target: pad each Q8_0
super-block 34 -> 36 bytes at upload so the payload is 4-byte aligned, then
use the proven aligned `from_raw_parts` u32-slice load.

- **Upload** (`weights.rs::upload_resident`): add a `info.dtype == 8`
  branch (Q8_0) before the raw-bytes `else`. For each 34-byte super-block,
  emit `[scale_lo, scale_hi, pad, pad, q0..q31]` (36 bytes; payload now at
  offset +4). 36 % 4 == 0, so `off = row*nb*36 + b*36` keeps `off + 4`
  4-aligned. Costs ~5.9% more VRAM for q8 tensors. CPU path is untouched
  (it reads the GGUF 34-byte layout); only the device copy is repacked, and
  the dequant math is identical, so CPU/GPU parity is preserved.
- **Kernel**: offset `* 34` -> `* 36`; payload load via an aligned u32
  slice: `let w32 = core::slice::from_raw_parts(w.as_ptr() as *const u32,
  w.len() / 4); let word = w32[(off + 4) / 4 + k];`.
- **Launcher**: `block_gemv_ptr` `block_bytes` for q8 callers 34 -> 36.
- **Tests**: `quantized_gemvs_match_cpu` and the nvidia_kernels q8 case feed
  the kernel GGUF-format blobs - repack the test input to 36 bytes (a small
  test helper) so the kernel sees the layout it expects.

## Decision criteria

- Spike (a) works AND bench gain >= ~10% -> ship A (minimal).
- Spike (a) fails, or A gains < ~10% -> ship B (aligned, robust).
- Do not ship a misaligned-load kernel that measures no better than today.

## Validation gates

1. Step-0 spike.
2. Existing `quantized_gemvs_match_cpu` (pins q8_gemv vs CPU `matvec_q`) +
   the nvidia_kernels q8 case - must stay within tolerance (dequant math is
   unchanged; only load width/layout moves).
3. `cargo fmt`, clippy default + nvidia `-D warnings`.
4. nvidia_forward lockstep: 13 steps token-exact, max|dlogit| <= 1e-4.
5. `CUDA_VISIBLE_DEVICES=1 BACKEND=nvidia scripts/parity.sh`: all PASS.
6. `scripts/bench.sh`: target median >= 15 tok/s; re-profile with nsys
   (`cuda_gpu_kern_sum`) to confirm q8_gemv time dropped (target <= 15
   ms/step) and record the new top kernels.

## Follow-ups (out of scope here, in order)

1. **P5d - CUDA graphs** (raw `cuGraph*`; cuda-core 0.5.1 has capture only):
   kills the ~553 q8_gemv launches/token + the GPU idle. Likely the bigger
   lever than further kernel micro-optimization; re-profile warm first.
2. **Expert vectorized loads** (P5b kernels still use scalar byte loads):
   ~5-7% now that q8 dominated; minor.
3. **P5e - expert prefetch** (overlap eviction H2D with compute).

## Outcome (2026-12-16): regressed, reverted - dead end

The step-0 spike passed: `as_ptr`, `.add()`, `read_unaligned`, and the
extraction casts all lower in cuda-oxide device code, so Approach A was
viable to build. Implemented it (8x unaligned `u32` payload loads) - it is
numerically bit-identical (the q8 parity tests pass unchanged).

**It regressed ~10%: bench 11.03 tok/s vs the 12.21 baseline.**

Why: the GPU was already handling the 32 scalar byte loads efficiently
(cached / coalesced at the warp level), so load count was not the real
cost. The vectorized version trades them for per-byte extraction ALU
(`shift` + `and` + an extra `u32->u8` cast) plus a misaligned
`read_unaligned` - which on GPU costs roughly two aligned loads plus a
merge. Net loss.

Approach B (repack to 36-byte aligned) was **not** attempted: it keeps the
same per-byte extraction overhead and only removes the misalignment
penalty, so it would very likely land neutral-to-slow as well. The packed-
byte dequant extraction is inherent to vectorizing this kernel.

Reverted to the scalar `q8_gemv`; the tree is clean against the P5b commit
and the baseline (~12 tok/s) is restored.

**Conclusion:** q8_gemv load-width vectorization is a dead end. The real
q8 costs are the ~553 launches/token (host launch overhead) and the GPU
idle - both CUDA-graphs territory. Pivot to **P5d**.

## Commit

Plan-only commit recording the investigation + negative result (no kernel
change survived).