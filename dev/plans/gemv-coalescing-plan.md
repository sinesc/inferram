# P8: coalesce the dequant gemv inner loops (warp-per-element)

Labelled P8 rather than P7: the QSA device-selection phase (`ba432df`) took that
number while the kernel work was being scoped.

## Why this phase

P6 ended with a clear attribution: GPU1 decode was ~51 ms/token of which ~47 ms
was kernel time against a ~10-13 ms bandwidth floor, and `q8_gemv` alone was
66% of it. Strata runs the same model on the same PCIe-limited card at 48.1
tok/s with its default (non-megakernel) kernels, so the gap was inside our
kernels, not the hardware.

The defect was in the lane-to-address mapping, not the load width. Every
quantized gemv used **one quant block per lane**:

```
let mut b = lane;              // lane 0 owns block 0, lane 1 owns block 1, ...
while b < nb { let off = row * nb * 34 + b * 34;
    let mut j = 0; while j < 32 { let q = w[off + 2 + j] ...; j += 1 }   }
```

So a warp's 32 lanes each scan their own 34-byte block serially: every
single-byte load instruction has a 34-byte inter-lane stride and therefore
requests ~32 separate sectors for 32 useful bytes. On the fused expert kernels
the same shape appears with a 144-210 byte stride (32 rows per warp), and for
the HC tensors (`nb = hc_low_rank / 32 = 8`) it additionally leaves **24 of 32
lanes idle**. `f32_gemv` was already written correctly (`i = lane; i += 32`),
which is what made the difference diagnosable.

## The change

**1. `q8_gemv`: invert the loop nest** (`nv-kernels/src/lib.rs`). Lanes take
*element positions* of the current 32-element block and the block loop strides
forward, so a warp load is 32 consecutive weight bytes (one sector) plus 128
consecutive activation bytes. This needs no repacking and no layout change, and
it works because a Q8_0 row dot is one flat sum - the f16 block scale folds into
each term, so no per-block reduction is required:

```
let mut b = 0;
while b + 4 <= nb {            // four blocks in flight to hide gather latency
    acc += (w[o + 2 + lane] as i8 as f32) * d0 * x[b * 32 + lane];  ...  b += 4; }
```

**2. `q8_gemv`: split K across warps (`seg`).** Warp-per-element alone is
optimal when there are enough rows to fill the device, but the HC `inject`
projection is 4 rows x 8192 inputs: unsplit, each lane serially scans 256
sub-blocks and the call runs on one SM (29 us for 35 KB). The kernel now takes a
`seg` parameter (1, 2, 4 or 8 - always dividing the 8 warps of a block), each
warp covers `nb / seg` sub-blocks, and the `seg` partials of a row are folded
through `SharedArray<f32, 8>` after `thread::sync_threads()`, reusing the
`block_sum_256` idiom. The host picks it in `q8_seg(rows, nb)`: split only while
`rows * seg < 1024` warps and never below 8 sub-blocks per warp, because the
fold costs a barrier. Both `q8_gemv` and `q8_gemv_ptr` pass it (8 kernel params
now, `blocks = ceil(rows * seg * 32 / 256)`).

**3. The four dequant helpers and five fused MoE kernels** rewritten the same
way: `q4k_dot_sb` / `q5k_dot_sb` / `q6k_dot_sb` / `iq4xs_dot_sb` (one super-block
per lane, caller folded 8 or 2 partials with guarded shuffles) became
`q4k_row_dot` / `q5k_row_dot` / `q6k_row_dot` / `iq4xs_row_dot` (whole row,
warp-cooperative, `lane` = element position, single `warp::reduce_sum_f32`).
`moe_gateup_silu_{q4k,q5k,iq4xs}` and `moe_down_{q5k,q6k}` go from
`RPB = 256 / SB` rows per block to one warp per row (`RPB = 8`), so the grids
grow 4x (gateup 128 -> 512) and 16x (down 128 -> 2048); host grid formulas
updated to match. Element-to-byte maps derived from the existing kernels and
checked by test, where `t` is the 32-element sub-block index and `p` the lane:

| format | bytes per 256-elem super-block | nibble byte | activation index |
|---|---|---|---|
| Q4_K | 144 | `16 + 32 * (t / 2) + p`, low nibble if `t` even | `sb * 256 + t * 32 + p` |
| Q5_K | 176 | `48 + 32 * (t / 2) + p` + bit `2 * (t / 2) + (t & 1)` of `16 + p` | `sb * 256 + t * 32 + p` |
| Q6_K | 210 | `64n + p` (m even) / `64n + 32 + p` (m odd), 2-bit top from `128 + 32n + p`, scale `192 + 8n + (p >> 4) + 2m` with `n = t / 4, m = t % 4` | `sb * 256 + t * 32 + p` |
| IQ4_XS | 136 | `8 + 16ib + (p & 15)`, low nibble for `p < 16` else high | `sb * 256 + 32ib + p` |

**4. Test metric fix.** `moe_gateup_silu_q4k_matches_reference` failed at
2.15e-3 after the change. That was the metric, not the kernel: `max_rel_err`
divides by `|ref|.max(1e-3)`, and this test's data has `mean |ref| = 2.7e7` with
some outputs near the floor (worst abs error 176 on a `2.6e8` value = 6.8e-7).
Added `norm_rel_err` (worst absolute deviation over mean magnitude), which the
other oracle tests already effectively use, and switched the fused-gateup
assertion to it: **6.48e-6**.

## Results (alternating A/B against `ba432df`, GPU1 = 4060 Ti x2, GPU0 = 5070 Ti)

| metric | before | after | gain |
|---|---|---|---|
| cold 64-token bench, GPU1 (`scripts/bench.sh` prompt) | 12.91 / 12.92 / 12.85 | **16.91** x3 | **+31%** |
| warm-profile 64-token, GPU1 | 15.2 | **21.2** | +39% |
| warm-profile 250-token, GPU1 | 16.5 (21.1 w/ q8 only) | **24.9** | +51% |
| warm-profile 250-token, GPU0 | 33.3 | **39.3** | +18% |
| kernel time per step, GPU1 (nsys, 120 tokens) | 50.95 ms | **29.82 ms** | -42% |

Inside the profile: `q8_gemv` total 33.5 -> 16.8 ms/step; lm_head call
6088 -> 2152 us (540 MB in 2.1 ms = **256 GB/s, 89% of the card's 288** -
solved); `moe_down_q5k` 4.66 -> 1.39 ms/step (3.3x). The `seg` split measured
+2.8% on GPU0 and neutral on GPU1, and it recovered the 1.5% that the 16x block
count cost GPU0 in the MoE change.

Against Strata on the same card: 48.1 tok/s vs our 16.9 cold / 24.9 warm, so the
gap narrowed from 2.9x to ~1.9x.

## Where GPU1 stands now

After this phase GPU1 is **link-co-bound**: H2D busy is 31.5 ms/step against
29.8 ms/step of kernels with 87% union GPU-busy. 8.6 GB over 120 tokens is
first-touch expert streaming (the profile keeps miss counts down but cannot
remove first touches). Kernel work still has headroom - `moe_gateup_silu_q4k`
(2.83 ms/step) did not improve the way `moe_down_q5k` did, and
`gdn_recurrence` (2.75 ms/step, 82 us for 4096 threads) is unchanged - but on
this card the next byte must come from the transfer path or from removing the
remaining 13% idle (CUDA graphs, now that P6 moved residency out of the layer).

## Validation

- `cargo fmt --check`; clippy `-D warnings` clean, default and `--features nvidia`.
- `cargo test --release --lib`: 97 passed, 1 ignored.
- `CUDA_VISIBLE_DEVICES=1 INFERRAM_NVIDIA_TEST=1 cargo test --release --features
  nvidia --test nvidia_kernels --test nvidia_forward --test nvidia_load`:
  10 + 2 + 2 pass, including `moe_step_matches_cpu` (all four expert dtypes),
  `qsa_crossover_matches_cpu`, and lockstep 13 steps token-exact vs CPU with
  max|dlogit| <= 2e-4 (summation order changed by design; outputs did not).
- PTX regenerated: 39 entries, `nv-kernels/artifact/qwen4_sm89.ptx` checked in.
- `BACKEND=nvidia scripts/parity.sh`: token-exact on GPU1 **and** GPU0.

## Follow-ups

1. Expert transfer path on the 2-lane card: batch the per-blob copies (Strata's
   `docs/BATCHED_DMA.md` uses one `cudaMemcpyBatchAsync` for a whole layer),
   which also removes per-copy event pairs.
2. Re-open CUDA graphs (P5d was rejected while residency was decided inside the
   layer; P6 removed that, and 1672 launches/token remain).
3. `moe_gateup_silu_q4k`: hoist the two `get_scale_min_k4` lookups per
   64 elements instead of per 32, and consider aligned `u16` nibble loads now
   that the mapping is position-based (element `t * 32 + p` pairs with
   `p & 1`, so 4 elements per lane can be a single 2-byte load).
4. `gdn_recurrence` fusion (deferred since P4).
5. Native sm_120 codegen for the Blackwell card, whose kernel times are
   issue-limited rather than sector-limited.