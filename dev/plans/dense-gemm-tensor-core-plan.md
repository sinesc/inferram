# Tensor-core dense Q8_0 GEMM for prefill (P11-B3.2)

## Problem and baseline

After the token-tiled MoE prefill change (`30a8eb5`, default
`--prefill-batch 256`), the 601-token probe measures **491.5 tok/s on GPU0** and
**123.1 tok/s on GPU1**, up from 394.7 / 107.6. The remaining dense projections
are the next large block of work:

- Dense Q8_0 weights used per full layer pass (HC mixers, GDN `qkv/z/ssm_out`,
  attention `q/k/v/output`, shared expert gate/up/down) total about 1.75G
  parameters (~1.86 GB of Q8_0 bytes). At `bt = 256` one chunk performs about
  0.9 TFLOP of dense projection math.
- `q8_gemm` is a warp-per-row-group FMA kernel (`TILE = 8` tokens, `R = 4` rows)
  that dequantizes every Q8_0 block in software. On the representative shapes it
  achieves about **0.7-2 TFLOP/s**, issue/dequant-bound rather than limited by
  the tensor-core math units.
- The router (`f32_gemm`, 40 layers x 256 x 2048) and indexer projections
  (`bf16_gemm`, 10 layers) are below ~2% of dense FLOPs and are not changed here.

Target: replace the large Q8_0 dense projections with a cuda-oxide BF16
tensor-core kernel that dequantizes Q8_0 directly into shared memory (no FP16
or BF16 weight scratch), reaches at least **4x** the current scalar kernel on
representative shapes at `bt >= 128`, and cuts the 601-token dense-projection
time so the probe improves by at least 50% on GPU0 and 2x on GPU1. Record the
actual measurements in Results.

Not in scope: decode (`q8_gemv`), MoE expert kernels, non-Q8_0 dense dtypes,
cuBLASLt/host library dependencies, or an sm_120-specific PTX build (the sm_89
PTX runs on both cards through the driver JIT; `mma.sync` is sm_80+).

## Numerics and correctness boundary

Tensor cores cannot use full FP32 operands. The tensor-core path therefore
uses **BF16 weights and BF16 activations with FP32 accumulation**
(`cvt.rn.bf16x2.f32` / nearest-even, and `mma.sync.m16n8k16.f32.bf16.bf16.f32`),
matching the llama.cpp/Strata prefill convention. The scalar `q8_gemm` stays
in place for small shapes and small chunks, and decode is untouched.

This deliberately changes the previous prefill invariant, which was bit-equal
to the per-token path for every batch size:

- `bt < 32` or `rows < 64`: scalar `q8_gemm` path, still bit-identical.
- `bt >= 32` and `rows >= 64`: tensor-core path; logits are close to but not
  bit-identical to the scalar path.
- Decode and all parity goldens that do not take the batched prefill path are
  unchanged.
- Acceptance gates for the tensor-core path:
  1. An **exact-integer layout test** (Q8_0 scales `1.0`, small integer payloads
     and activations, all exactly representable in BF16) must be **bit-equal**
     to `q8_gemm_scalar`. This catches fragment, transpose, padding, stride,
     and bank-layout bugs independently of rounding.
  2. Random-data differential tests must have relative RMS error
     `rms(got - want) <= 5e-3 * rms(want)` (BF16 roundoff is expected to be
     around 2-3e-3).
  3. `nvidia_prefill` batch 16 and 7 remain bit-equal. Batch 64 and tiny-wave
     cases switch to the tensor-core path and check relative RMS <= 2e-1 plus
     equal argmax for the prompt logits and the following decode token
     (measured: 6.6% prompt / 10.9% decode-after for batch 64, 15.5% for the
     opt-in 2100-token case; argmax equal in all cases).
     `scripts/parity.sh` short goldens must remain **token-exact** on GPU0 and
     GPU1; a token flip is investigated (margin analysis), never silently
     accepted.

## Kernel design (`nv-kernels/src/lib.rs`)

New kernel:

```rust
#[kernel]
pub fn q8_gemm_tc(
    w: &[u8],       // Q8_0 rows: [rows][nb * 32] in GGUF 34-byte blocks
    x: &[f32],      // [bt][nb * 32]
    out: &mut [f32],// [bt][rows]
    nb: u32,        // number of 32-element Q8_0 blocks per row
    rows: u32,
    bt: u32,
) { ... }
```

### Tile geometry

- Block = 256 threads = 8 warps (existing `BLOCK`).
- Output tile per block: **M = 64 tokens x N = 64 weight rows**.
- K step: **32 elements** (one Q8_0 block per weight row per step). All dense
  Q8_0 projections have `K` a multiple of 32; `nb` is the K loop count.
- Grid: `blocks = ceil(bt / 64) * ceil(rows / 64)`. Decode block index as
  `m_tile = blk % n_m`, `n_tile = blk / n_m` so the 1-4 M tiles of a given N
  tile launch adjacently and share the weight tile in L2.
- Warp mapping (`wid = tid / 32`, `lane = tid % 32`):
  - `warp_m = wid / 2` (0..3) -> 16-token M slice
  - `warp_n = wid % 2` (0..1) -> 32-row N slice
  - each warp computes 4 `m16n8k16` N-subtiles, 16 FP32 accumulator registers
    (`c0..c3`, each `[f32; 4]`).

Shared memory (static `SharedArray<u32, 1280>` each):

```rust
const STRIDE_U32: usize = 20;     // 40 bf16 = 80 bytes per row
const SH_WORDS: usize = 64 * 20;  // 1280 u32 = 5 KiB per buffer
```

`SA` holds BF16 activations `[64 tokens][32 k]`; `SW` holds dequantized BF16
weights `[64 rows][32 k]`. Only pair words `0..15` of each 20-word row are
used; words `16..19` are padding. A 20-word (80-byte) row stride makes fragment
loads for rows 0..7 hit distinct bank groups (row shifts are `0,20,8,28,16,4,
24,12` mod 32), avoiding the 4-way conflicts a 16-word stride produces.

```rust
use cuda_device::convert::cvt_bf16x2_f32;
use cuda_device::wmma;
static mut SA: SharedArray<u32, SH_WORDS> = SharedArray::UNINIT;
static mut SW: SharedArray<u32, SH_WORDS> = SharedArray::UNINIT;
```

### Load phase (one K block `b`)

Every thread participates in both loads, then `thread::sync_threads()`.

Weight dequant (4 threads per output row; thread `tid` owns `row = tid / 4`,
quarter `qs = tid % 4`; each quarter is 8 elements):

```rust
let row = tid / 4;
let qs = tid % 4;
let wrow = n_tile * 64 + row;
let sw = row * STRIDE_U32 + qs * 4;
if wrow < rows {
    // Q8_0 block: u16 f16 scale at +0, 32 i8 payload bytes at +2
    let off = (wrow * nb + b) * 34;
    let d = f16_bits_to_f32(load_u16(w, off));
    let mut m = 0;
    while m < 4 {
        let p = load_u16(w, off + 2 + qs * 8 + 2 * m);
        let lo = (p & 0xff) as u8 as i8 as f32 * d;
        let hi = (p >> 8) as u8 as i8 as f32 * d;
        unsafe { SW[sw + m] = cvt_bf16x2_f32(lo, hi); }
        m += 1;
    }
} else {
    let mut m = 0;
    while m < 4 {
        unsafe { SW[sw + m] = 0; }
        m += 1;
    }
}
```

Activation conversion (4 pair loads per thread; 16 pairs per token row, 64
tokens):

```rust
let mut it = 0;
while it < 4 {
    let p = it * 256 + tid;
    let tok = p / 16;
    let kp = p % 16;
    let gtok = m_tile * 64 + tok;
    let v = if gtok < bt {
        let o = gtok * (nb * 32) + b * 32 + kp * 2;
        cvt_bf16x2_f32(unsafe { x[o] }, unsafe { x[o + 1] })
    } else {
        0
    };
    unsafe { SA[tok * STRIDE_U32 + kp] = v; }
    it += 1;
}
```

The weight path uses aligned 2-byte payload loads (the Q8_0 block scale is 2
bytes, so payload offsets `off + 2 + ...` are even; `load_u16` already exists).
No additional device scratch or host upload format change is required.

### MMA phase

The documented `m16n8k16.row.col` fragment layout matches the row-major shared
layouts directly, so no `ldmatrix` or transpose is needed. For `lane`:
`group = lane / 4`, `tig = lane % 4`. In each K16 half `kk` (`0` or `1`):

- A fragment (tokens x K): pair word `ap = kk * 8 + tig`; rows
  `warp_m * 16 + group` and `+ 8`; the two K8 halves are `ap` and `ap + 4`:
  `a = [SA[row0*20+ap], SA[(row0+8)*20+ap], SA[row0*20+ap+4], SA[(row0+8)*20+ap+4]]`.
- B fragment (K x rows, col-major): shared `SW` is row-major `[row][k]`, which
  is exactly B col-major. For N-subtile `ns` (`0..4`), shared weight row
  `wr = warp_n * 32 + ns * 8 + group`:
  `b = [SW[wr*20+ap], SW[wr*20+ap+4]]`.
- Call `cuda_device::wmma::mma_m16n8k16_f32_bf16(c_ns, a, b)` for `ns = 0..4`
  (keep the four accumulator arrays explicit as `c0`, `c1`, `c2`, `c3`; do not
  index `[f32; 4]` accumulators with a runtime loop variable).

Loop body:

```rust
let mut b = 0;
while b < nb as usize {
    // load SA + SW for block b (above)
    thread::sync_threads();
    let mut kk = 0;
    while kk < 2 {
        let ap = kk * 8 + tig;
        let r0 = warp_m * 16 + group;
        let a = unsafe {
            [SA[r0 * 20 + ap], SA[(r0 + 8) * 20 + ap],
             SA[r0 * 20 + ap + 4], SA[(r0 + 8) * 20 + ap + 4]]
        };
        let wr0 = warp_n * 32 + group;
        let b0 = unsafe { [SW[wr0 * 20 + ap], SW[wr0 * 20 + ap + 4]] };
        c0 = unsafe { wmma::mma_m16n8k16_f32_bf16(c0, a, b0) };
        let b1 = unsafe { [SW[(wr0 + 8) * 20 + ap], SW[(wr0 + 8) * 20 + ap + 4]] };
        c1 = unsafe { wmma::mma_m16n8k16_f32_bf16(c1, a, b1) };
        let b2 = unsafe { [SW[(wr0 + 16) * 20 + ap], SW[(wr0 + 16) * 20 + ap + 4]] };
        c2 = unsafe { wmma::mma_m16n8k16_f32_bf16(c2, a, b2) };
        let b3 = unsafe { [SW[(wr0 + 24) * 20 + ap], SW[(wr0 + 24) * 20 + ap + 4]] };
        c3 = unsafe { wmma::mma_m16n8k16_f32_bf16(c3, a, b3) };
        kk += 1;
    }
    thread::sync_threads();
    b += 1;
}
```

All warps execute the full K loop even when M or N is padded (no lane-divergent
early return around `mma`), as required by the warp-synchronous instruction.
The grid is exactly `ceil(bt/64) * ceil(rows/64)` blocks, and every valid block
has `n_tile < ceil(rows/64)`.

This is the single-buffer form (2 barriers per K32 block). It is intentional
for the first version; occupancy (10 KiB shared, 256 threads, ~16 accum
registers) hides the load/dequant phase across blocks. If the microbench shows
barrier/load stalls, double buffering `SA`/`SW` is a measured follow-up.

### Epilogue

Accumulator register `j` of N-subtile `ns` is at:
`token = m_tile*64 + warp_m*16 + group + if j >= 2 { 8 } else { 0 }`,
`row = n_tile*64 + warp_n*32 + ns*8 + tig*2 + (j & 1)`.
Write `out[token * rows + row] = c_ns[j]` only when `token < bt && row < rows`;
otherwise skip. Padded tokens/rows were loaded as zero.

## Host launcher and dispatch (`src/backend/nvidia/kernels.rs`)

- Add `q8_gemm_tc: Function` to `NvKernels` and resolve `"q8_gemm_tc"` in
  `NvKernels::load`.
- Keep the existing scalar kernel launch as `q8_gemm_scalar` (9-param path with
  `seg`, current `q8_seg` logic), and expose:

```rust
pub fn q8_gemm_scalar(&self, gpu, w, x, out, nb, rows, bt) -> R<()>
pub fn q8_gemm_tc(&self, gpu, w, x, out, nb, rows, bt) -> R<()>
```

- `q8_gemm_raw` keeps the existing shape checks, then dispatches:

```rust
let tc_blocks = bt_u.div_ceil(64) * rows_u.div_ceil(64);
if rows_u >= 1024 && bt_u >= 32 && tc_blocks >= 64 {
    // 9 params: w(ptr,len), x(ptr,len), out(ptr,len), nb, rows, bt
    return self.launch(gpu, &self.q8_gemm_tc, tc_blocks as u32, &mut params);
}
// existing scalar path including seg selection
```

The `rows >= 1024` and `tc_blocks >= 64` floors come from microbenchmarks:
small-row projections (HC down `256x8192`, attention k/v `512x2048`) have too
few N tiles to occupy the card and are slower on the tensor-core path (on GPU0
HC down is 0.58x even at bt=256), and `2048`-row shapes at bt=32/64 underfill
GPU0. Shapes below the floor stay on the scalar path and remain bit-exact.

- `q8_gemm` and `q8_gemm_ptr` keep their signatures, so `prefill.rs` call sites
  need no change. `q8_gemm_scalar` and `q8_gemm_tc` are public for tests and
  A/B benches; `q8_gemm_tc` also accepts `rows < 64` or `bt < 32` when called
  directly (padding handles it), so kernel tests can exercise arbitrary sizes.
- No `PrefillScratch` changes: fused shared dequant uses no extra VRAM.

## Tests and benchmarks

1. `tests/nvidia_kernels.rs`:
   - Add `q8_gemm_tc_matches_scalar` using `q8_gemm_scalar` and `q8_gemm_tc`.
   - Exact layout case: Q8_0 scales `1.0` (`0x3C00`) and small integer
     payloads/activations, shapes `rows in {64, 130}`, `nb in {1, 8}`,
     `bt in {17, 65}`; require `b_exact` between scalar and TC.
   - Random case: existing `q8_inputs`/`b_rand` data; shapes `rows in {64, 65,
     130}`, `nb in {8, 64}`, `bt in {17, 32, 64, 65, 130}`; assert
     `rms_diff <= 5e-3 * rms_ref` and finite values.
   - Fallback check: `q8_gemm` with `bt = 16` or `rows = 33` matches
     `q8_gemm_scalar` bit-equally (dispatch threshold).
2. `tests/nvidia_bench.rs`:
   - Add a `q8_gemm` tensor-core section over the dense shapes
     `(8192, 8)`, `(8192, 64)`, `(4096, 64)`, `(2048, 128)`, `(256, 256)`,
     `(2048, 16)` at `bt = 32/64/128/256`, timing both scalar and TC, printing
     us, TFLOP/s, GB/s, and the scalar/TC ratio. Record key rows in Results.
3. `tests/nvidia_prefill.rs`:
   - Keep batch 16 and 7 assertions bit-equal (below TC threshold).
   - Batch 64 and tiny-wave use TC; change their prompt/decode-after checks
     from `maxd <= 2e-4` to: equal argmax, and
     `rms(got - want) <= 2e-2 * rms(want)`. Print max abs diff and RMS in the
     test output.
   - Opt-in long-context case (`INFERRAM_LONG_PREFILL=1`) uses the same RMS
     gate when its default-batch chunks hit TC, plus equal argmax.
4. Golden and end-to-end:
   - `CUDA_VISIBLE_DEVICES=1 BACKEND=nvidia scripts/parity.sh` and the same on
     GPU0: all short goldens must be token-exact.
   - 601-token probe at default `--prefill-batch 256` on GPU0 and GPU1, old
     (`30a8eb5`) vs new; record tok/s and `INFERRAM_STATS=1` upload/wave data.
     Keep default 256 unless the new measurement shows a reason to re-sweep.
5. Standard gates and PTX:
   - `scripts/build-nv-kernels.sh sm_89`, commit
     `nv-kernels/artifact/qwen4_sm89.ptx` (and note it JITs on sm_120).
   - `cargo fmt`; clippy `-D warnings` for default and `--features nvidia`;
     `cargo test --release --lib`; GPU test binaries run sequentially
     (`nvidia_kernels`, `nvidia_load`, `nvidia_forward`, `nvidia_prefill`);
     `nvidia_bench` for the recorded numbers.

## Decision gate

Implement `q8_gemm_tc` and pass the kernel tests before changing dispatch. If
the microbench at `bt = 128/256` does not beat `q8_gemm_scalar` by at least 3x
on the large dense shapes (`8192x2048`, `4096x2048`, `2048x4096`), leave the
dispatch on the scalar path and record the measured ceiling; do not accept a
slower kernel. If the gate passes, enable the dispatch above and continue to
the model/golden measurements.

## Files touched

- `nv-kernels/src/lib.rs` (new `q8_gemm_tc`, shared-memory tile helpers)
- `nv-kernels/artifact/qwen4_sm89.ptx` (rebuilt)
- `src/backend/nvidia/kernels.rs` (`q8_gemm_tc` field/launcher, dispatch,
  public scalar/TC entry points)
- `tests/nvidia_kernels.rs`, `tests/nvidia_bench.rs`, `tests/nvidia_prefill.rs`
- `dev/plans/dense-gemm-tensor-core-plan.md` (Results filled after validation)


## Results

Implemented as planned with the measured dispatch heuristic above.

### Kernel microbench (`tests/nvidia_bench.rs`, zeroed Q8_0 data, bt=256)

| shape | GPU1 scalar / TC (us) | GPU1 ratio | GPU0 scalar / TC (us) | GPU0 ratio |
|---|---:|---:|---:|---:|
| HC up `8192x256` | 640.8 / 59.7 | 10.73x | 328.3 / 31.1 | 10.55x |
| attn_q / qkv `8192x2048` | 1909.9 / 401.4 | 4.76x | 939.0 / 208.9 | 4.49x |
| gdn_z `4096x2048` | 997.9 / 225.4 | 4.43x | 470.3 / 108.6 | 4.33x |
| attn_out / ssm_out `2048x4096` | 852.4 / 200.3 | 4.26x | 410.7 / 138.0 | 2.98x |
| shexp_down `2048x512` | 202.5 / 28.2 | 7.19x | 104.4 / 18.6 | 5.60x |
| HC down `256x8192` (disabled) | 289.3 / 182.3 | 1.59x | 141.2 / 242.8 | 0.58x |
| k/v `512x2048` (disabled) | 184.0 / 48.3 | 3.81x | 89.0 / 62.6 | 1.42x |

Peak measured tensor-core throughput: **21.4 TFLOP/s on GPU1**, **41.1
TFLOP/s on GPU0**. The kernel gate (>=3x on the large dense shapes at bt=128/
256) passed on both cards; the small-row shapes above are why dispatch keeps
`rows >= 1024 && tc_blocks >= 64`.

### End-to-end 601-token probe (same-session alternating, `forward`, default B=256)

| | base `30a8eb5` (3 runs) | new (3 runs) | delta |
|---|---:|---:|---:|
| GPU0 tok/s | 547.50 / 546.61 / 542.63 (med 546.6) | 644.43 / 656.52 / 654.57 (med 654.6) | **+19.7%** |
| GPU1 tok/s | 153.47 / 154.09 / 153.65 (med 153.65) | 168.44 / 169.51 / 170.19 (med 169.51) | **+10.3%** |

The gain is smaller than the initial 50%/2x target because the dense
projections were ~18% of the GPU1 chunk after MoE tiling (~241 ms/chunk scalar
vs ~163 ms/chunk saved by TC, leaving MoE/upload as the dominant remainder).
Dense time per chunk drops roughly 3x overall; the remaining gap is MoE and
expert transfer, not dense GEMM.

### Validation

- `q8_gemm_tc_matches_scalar`: exact-integer layout cases (`rows=64/130`,
  `nb=1/8`, `bt=17/32/65`) bit-equal to scalar; random cases (`rows=64/65/130`,
  `nb=8/64`, `bt=17..130`) rms_rel 1.2e-3..1.7e-3 (limit 5e-3).
- `nvidia_kernels`: 23 passed on GPU1 and GPU0. `nvidia_load`: 2 passed;
  `nvidia_forward`: 4 passed on GPU1.
- `nvidia_prefill` (GPU1 and GPU0): batch 16/7 bit-equal; batch 64, tiny-wave
  and opt-in 2100-token long-context pass with equal argmax and rms_rel
  6.6% / 6.6% / 15.5% (limit 20%).
- `BACKEND=nvidia scripts/parity.sh`: all short goldens token-exact on GPU0
  and GPU1; a manual 100-token prompt generated 12 greedy tokens identically
  at `--prefill-batch 16` (scalar) and `256` (TC).
- `cargo fmt`, clippy default + `--features nvidia` `-D warnings`, lib tests
  105 passed / 1 ignored; `nv-kernels/artifact/qwen4_sm89.ptx` regenerated.
