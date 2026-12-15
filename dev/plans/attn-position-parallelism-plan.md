# Attention position parallelism (batched prefill)

Status: DRAFT (uncommitted; commits together with the implementation).

## Goal

Cut batched-prefill time further by running the per-position QSA selection +
attention for all positions of a chunk in parallel across the thread pool,
instead of the current sequential per-position loop in `attn_step_batch`.

Context: prefill batching (commit 5949cbd) measured 2100-token prefill at
169 s (12.4 tok/s). Phase profile: `token_mixer` is ~54 ms/token, of which
attention is ~2.5 ms/position/layer - currently SINGLE-THREADED per position
(4.2M MACs at width 2051 on one core). GDN recurrence (~28 ms/token) stays
sequential (state dependency; WY-form chunking is a separate future plan).

**Invariant (same as prefill batching): results must be f32 bit-identical.**
Parallelism is across positions; per-position arithmetic, accumulation order,
and selection output must not change. Gates: differential test
(`INFERRAM_DIFF_TEST=1`, exact equality vs the per-token reference path) and
the 3 short goldens unchanged.

## Why it is sound

For a chunk starting at `pos0` with `b` positions, position `t` (absolute
position `pos = pos0 + t`) computes:

1. **Selection**: scores cached indexer blocks + partial tail against its
   query, causal window = cells `0..=pos`. Everything it reads:
   - indexer raw keys `0..=pos` and block cache entries for blocks completed
     at or before `pos`. Block `blk` is filled by position `(blk+1)*r - 1`,
     so all blocks in `t`'s window are filled by positions `<= t`.
   - its own normed+roped indexer query row (disjoint per position).
   `qsa_score_and_select` is a pure function of its inputs (no shared state
   is mutated), so its output for position `t` does not depend on when or
   where it runs.
2. **Attention**: reads KV cells `0..=pos` (its own k/v included) and its own
   q rows; writes only its own `attn_gated[t*og_len..]` row.

So the whole step splits into two phases:

- **Phase A (sequential, cheap, ~10 us/position)**: store indexer key (+ fill
  block cache when the block completes), norm+rope the indexer query and q/k,
  append k/v (f16) to `sess.kv`. Sequential because block-cache fills read a
  block's raw keys, which are written by concurrently-running positions.
  After phase A, `sess.indexer` and `sess.kv` are immutable for this layer.
- **Phase B (parallel over positions)**: selection + scores/softmax/
  accumulate/gate, reading `sess` immutably, writing disjoint
  `attn_gated` rows. `pool::parallel_for` with dynamic chunk claiming handles
  the cost gradient (later positions are more expensive) without manual
  balancing.

Writes in phase B are disjoint per position, so the existing `ParContribs`
pattern (UnsafeCell over the output buffer, one writer per disjoint region,
used by `moe_step_batch`) applies unchanged. Nested `parallel_for` is not
introduced (selection/attend are sequential inside the callback); the pool's
depth guard would handle it anyway.

## Design

### A1 - extract the attend core (pure refactor)

Move the scores/softmax/accumulate/gate block out of `attn_position` into a
shared helper:

```rust
/// Attention over already-selected cells: scores (GQA, simd::dot),
/// per-head softmax, v accumulation, output gate. Read-only on the KV
/// cache; writes the [hd*nh] gated row. `qg` must already be normed+roped.
fn attn_attend_cells(
    &self,
    sess: &Session,          // read-only: sess.kv[slot]
    slot: usize,
    il: usize,
    qg: &[f32],
    selected: &[u32],
    attn_gated: &mut [f32],
    sc: &mut AttnPosScratch,
) -> R<()>
```

- `attn_position` (reference path, used by `forward_token`/decode) calls it
  after its own store/norm/append - identical code, identical order, so
  bit-identical by construction. `pos` is no longer needed by the helper
  (rope was done in phase A / by the caller); drop it from the signature.
- The batched path (A2) calls the same helper from phase B - one
  implementation, no duplicated attention math.

Gate: lib tests + `cargo test --release --test parity_golden`.

### A2 - split `attn_step_batch` into phase A + phase B

Keep the batched projections (matmul_q for q/k/v/indexer q/indexer k/output)
exactly as they are. Replace the per-position `attn_position` loop with:

```rust
// ---- phase A: per-position stores + norms + KV append (sequential)
let ratio = a.compress_ratios[il];
let stride = (pos0 + b).min(a.indexer_top_k + ratio.saturating_sub(1));
let mut sc_a = AttnPosScratch::new(hd, nkv, nh, stride.max(1));
for t in 0..b {
    let pos = pos0 + t;
    self.store_indexer_row(sess, slot, il, pos, &idx_k_all[t * d..(t + 1) * d])?;
    self.indexer_q_norm_rope(il, &mut idx_q_all[t * qd..(t + 1) * qd], pos)?;
    // q norm+rope in place (qg_all row)
    for h in 0..nh {
        sc_a.qt.copy_from_slice(&qg_all[t * wq_len + h * 2 * hd
            .. t * wq_len + h * 2 * hd + hd]);
        kernels::rms_norm_gamma(&sc_a.qt, q_norm, eps, &mut sc_a.qh);
        kernels::rope_text(&mut sc_a.qh, pos, ts, n_rot);
        qg_all[t * wq_len + h * 2 * hd..t * wq_len + h * 2 * hd + hd]
            .copy_from_slice(&sc_a.qh);
    }
    // k norm+rope -> f16 append
    for h in 0..nkv {
        kernels::rms_norm_gamma(&kk_all[t * kv_len + h * hd..t * kv_len + (h + 1) * hd],
            k_norm, eps, &mut sc_a.kt);
        kernels::rope_text(&mut sc_a.kt, pos, ts, n_rot);
        sc_a.kn[h * hd..(h + 1) * hd].copy_from_slice(&sc_a.kt);
    }
    let base = pos * nkv * hd;
    let kv = &mut sess.kv[slot];
    for h in 0..nkv {
        for i in 0..hd {
            kv.k[base + h * hd + i] = fp32_to_fp16(sc_a.kn[h * hd + i]);
            kv.v[base + h * hd + i] = fp32_to_fp16(vv_all[t * kv_len + h * hd + i]);
        }
    }
}

// ---- phase B: selection + attend, parallel over positions
let sess_ref = &*sess;                       // immutable reborrow
let pc = ParContribs(std::cell::UnsafeCell::new(attn_gated.as_mut_ptr()));
let pc_ref = &pc;
let qg_ref = &qg_all;
let idxq_ref = &idx_q_all;
let failed = std::sync::atomic::AtomicBool::new(false);
pool::parallel_for(b, 4, &|start, end| {
    let err = &failed;                       // latch, as in moe_step_batch
    let mut sc = AttnPosScratch::new(hd, nkv, nh, stride.max(1));
    for t in start..end {
        if err.load(std::sync::atomic::Ordering::Relaxed) {
            break;
        }
        let pos = pos0 + t;
        let n_cached = pos + 1;
        let width = n_cached.min(a.indexer_top_k + ratio.saturating_sub(1));
        sc.selected.clear();
        if n_cached <= width {
            sc.selected.extend(0..n_cached as u32);       // dense
        } else {
            match self.qsa_select_cells(sess_ref, slot, il,
                    n_cached, width, &idxq_ref[t * qd..(t + 1) * qd]) {
                Ok(sel) => sc.selected.extend_from_slice(&sel),
                Err(_) => { err.store(true, std::sync::atomic::Ordering::Relaxed); break; }
            }
        }
        // take: the helper needs &mut sc AND the selection slice separately
        let selected = std::mem::take(&mut sc.selected);
        let row = unsafe { &mut (*pc_ref.0.get())[t * og_len..(t + 1) * og_len] };
        if let Err(_) = self.attn_attend_cells(sess_ref, slot, il,
                &qg_ref[t * wq_len..(t + 1) * wq_len], &selected, row, &mut sc) {
            err.store(true, std::sync::atomic::Ordering::Relaxed);
        }
    }
    Ok(())
});
if failed.load(std::sync::atomic::Ordering::Relaxed) {
    return Err(ModelError("attention position failed".into()));
}
```

Notes:
- Error handling: the `moe_step_batch` latch pattern verbatim
  (`AtomicBool` + generic `ModelError` after the region). Errors here are
  effectively impossible (no I/O in selection/attend), but keep the `R<()>`
  contract.
- `qsa_select_cells` already takes `&Session` - no signature change.
- Per-call `AttnPosScratch` inside the callback (b/4 allocations per layer
  instead of 1): measured free earlier (glibc dynamic mmap threshold adapts;
  the hoisting experiment showed ~0 gain). Keep it simple; a thread-local
  scratch is a possible follow-up if profiling disagrees.
- Chunk size 4: positions within a range have near-equal cost; dynamic
  claiming balances the cheap-early/expensive-late gradient. `b=1` never
  reaches here (1-token chunks dispatch to `forward_token`).
- `attn_position` keeps its current sequential structure for the reference
  path (store -> select -> norm/rope -> append -> `attn_attend_cells`).
- No changes to `kernels`, `pool`, `simd`, or the reference path's arithmetic.

### A3 - measure + finalize

- `INFERRAM_LONG_CTX=1 cargo test --release --test long_ctx -- --nocapture`:
  2100-token prefill timing (~3 min) + 4 decode steps (must stay ~7.5 tok/s;
  decode goes through `forward_token`/`attn_position`, which only gains a
  call through `attn_attend_cells`).
- `INFERRAM_PHASES=1` generate profile on a ~2k prompt to confirm
  `token_mixer` dropped (~54 -> ~30 ms/token expected).
- `cargo clippy --all-targets` (0 warnings), `cargo fmt`, full release suite.
- Update README perf numbers if the measured delta is significant.

### A4 - 16k golden (opt-in, needs user heads-up first, ~25 min)

`INFERRAM_LONG_CTX=1 cargo test --release --test long_ctx` already covers
2100; the 16k golden (`parity_golden.txt::longctx16k` via
`INFERRAM_INCLUDE_LONG=1 cargo test --release --test parity_golden`) is the
final long-context verification of the whole batching work. Run once, after
A3 numbers look right.

## Expected outcome (honest estimate)

- Attention ~2.5 ms/position/layer single-threaded -> ~0.3-0.5 ms amortized
  at 8 threads; selection (0.15 ms/layer at 2100 ctx, ~1.1 ms at 16k) also
  parallelized.
- `token_mixer` ~54 -> ~30 ms/token; prefill 2100: ~169 s -> ~120-130 s
  (~2.5x total vs the pre-batching 314 s).
- 16k benefits relatively more (attention width is capped, selection grows
  with context - both parallelized): ~90 -> ~60 ms/token.
- Decode unchanged. GDN (~28 ms/token) is the next sequential floor; WY-form
  chunked GDN is out of scope (separate plan, order-changing, golden-gated).

## Open questions

1. Phase B chunk size: 4 positions per parallel_for chunk. OK, or prefer
   1 (finer balance, more scratch allocs) / 8?
2. Per-call scratch allocation in phase B (measured free earlier) vs a
   thread-local scratch pool? Plan assumes per-call for simplicity.
3. Anything else you want folded in before implementation (e.g. the same
   phase split for the GDN conv/prologue - currently judged negligible at
   ~0.1 ms/token)?

## Out of scope

- WY-form chunked GDN prefill (changes recurrence order; separate plan).
- Tiled/cross-head attention kernel restructuring (order-changing).
- MoE worker scratch hoisting / hc_mix element-wise SIMD (independent
  follow-ups, each its own small change).