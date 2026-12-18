# Decode token-boundary host bubble

## Problem (measured)

Steady-state GPU decode spends ~430 us per token with the device completely idle
between the end of one token (`mark_done`) and the first kernel of the next
(`q5k_dequant_row`). nsys (GPU0, 5070 Ti, 250-token run, current build):

```
boundary gap (mark_done end -> next token's first kernel):
  mean 430.6 us   p50 421.4 us   p90 477.0 us   max 1012.8 us
  (steady-state token span 10.35 ms, kernels 9.50 ms, inter-kernel gaps 0.42 ms)
runtime API trace inside one gap: two cuLaunchKernel calls only, the first at
+412.4 us - i.e. ~412 us of pure host code, then the two token-opening launches.
```

That is ~4% of a GPU0 token and ~1.8% of a GPU1 token, all of it host work that
the next token cannot start without. The host path in the gap is, in order:

1. `forward_token` tail: status check, `weights.logits_pinned()[..vocab].to_vec()`
   (a 993 KB allocation + copy: **38 us** measured), `profile_end_token`.
2. The generation loop's `sampler::sample_step(&logits, temp, ...)`.
3. `forward_token` head: checks, `begin_token`, the first two launches.

Measured on this machine (`cargo test --release --test sampler_time`, 248 320
logits, then removed):

| call | time |
|---|---:|
| `to_vec` of 248 320 f32 (993 KB) | 38 us |
| `sampler::argmax` | 127-200 us |
| `sampler::sample_step(temp = 0.0)` (greedy) | **434-498 us** |
| 4-lane unrolled argmax | 38-66 us |
| `sample_step(temp = 1.0, top_k = 0, top_p = 1.0)` | **9.12 ms** |
| `sample_step(temp = 1.0, top_k = 50, top_p = 0.95)` | **6.82 ms** |

Two causes:

- **Greedy** (the default temp in both CLI and server, and every benchmark/parity
  run): `sample_step` calls `argmax` over the whole vocabulary, then calls
  `sample()`, which scans all logits *again* to build `cand: Vec<usize>`
  (1 MB allocated and 248 320 pushes), and then runs a second argmax over `cand`.
  ~300 us of that 350-390 us in-situ sampling time is pure duplication.
- **Sampled** (server opt-in): `sample()` builds `cand` (1 MB), then
  `pairs: Vec<(usize, f32)>` (4 MB, 16-byte entries), then `sort_by` over
  all 248 320 pairs - three full passes and ~5 MB of per-token allocations.
  At 9.1 ms/token this dwarfs the GPU step it follows.

## Target

- Greedy boundary gap: **430 us -> <= 150 us** (expect ~110 us: 65 us argmax +
  38 us `to_vec` + ~10 us misc) => **+3% GPU0, +1.3% GPU1**.
- Sampled step (`temp > 0`): **9.1 ms -> <= 2 ms**, without allocating multi-MB
  buffers per token.
- No numeric or stop-token behaviour change for finite logits; token output of
  greedy decode (parity goldens) must stay bit-identical.

## Step 1 - `argmax`: one unrolled, NaN-safe pass (`src/sampler.rs`)

Replace the 0/1-element-per-iteration `match best` loop with four independent
maxima that merge in index order. Four lanes break the compare dependency chain
(measured 38-66 us vs 127-200 us); merging by `(value desc, id asc)` keeps the
"ties to the lower id" rule, and starting each lane at `NEG_INFINITY` with a
strict `>` skips NaN and `-inf` alike.

```rust
/// Highest logit, ties to the lower id. NaN and -inf entries are not
/// candidates (a leading NaN used to win; it no longer does), so a slice with
/// no finite entry returns None.
pub fn argmax(logits: &[f32]) -> Option<u32> {
    const LANES: usize = 4;
    let mut val = [f32::NEG_INFINITY; LANES];
    let mut idx = [u32::MAX; LANES];
    let mut i = 0usize;
    let n = logits.len();
    while i + LANES <= n {
        for j in 0..LANES {
            let l = logits[i + j];
            if l > val[j] {
                val[j] = l;
                idx[j] = (i + j) as u32;
            }
        }
        i += LANES;
    }
    while i < n {
        let l = logits[i];
        if l > val[0] {
            val[0] = l;
            idx[0] = i as u32;
        }
        i += 1;
    }
    let mut best_v = f32::NEG_INFINITY;
    let mut best_i = u32::MAX;
    for j in 0..LANES {
        if idx[j] == u32::MAX {
            continue;
        }
        if val[j] > best_v || (val[j] == best_v && idx[j] < best_i) {
            best_v = val[j];
            best_i = idx[j];
        }
    }
    (best_i != u32::MAX).then_some(best_i)
}
```

Tests (`src/sampler.rs`): keep `argmax_prefers_lower_id_on_ties`, add
- leading NaN is skipped (`[NaN, 1.0, 2.0, 2.0] -> Some(2)`),
- all NaN / all `-inf` / empty -> `None`,
- ties spanning lanes keep the lower id (`[5.0, 1.0, 5.0, 1.0, ...] -> Some(0)`),
- a slice whose length is not a multiple of 4 still finds the tail maximum.

## Step 2 - greedy fast path (`src/sampler.rs`)

`sample_step` must do exactly one scan when greedy, and `sample()` must not
build `cand` when greedy:

```rust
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
        return if stop_ids.contains(&id) { None } else { Some(id) };
    }
    let next = sample(logits, temp, top_k, top_p, rng)?;
    if stop_ids.contains(&next) {
        None
    } else {
        Some(next)
    }
}
```

and at the top of `sample()`:

```rust
if logits.is_empty() {
    return None;
}
if temp <= 0.0 {
    return argmax(logits);
}
```

Behaviour notes:
- all `-inf` / empty: `argmax` is `None`, so `sample_step` returns `None` and
  `sample` returns `None` - same as today.
- stop detection is unchanged: a greedy stop token still terminates the turn
  before the token is emitted.

## Step 3 - sampled path: no full-vocab sort, no per-call allocation (`src/sampler.rs`)

`cand` disappears; candidates live in a thread-local `Vec<(f32, u32)>` of
`(scaled logit, id)`, filled in ascending id order and reused across tokens.
`exp()` is never stored: it is summed over the whole vocabulary once for the
top-p normaliser, then computed on the fly for the few kept candidates.

```rust
thread_local! {
    static SCRATCH: std::cell::RefCell<Vec<(f32, u32)>> =
        const { std::cell::RefCell::new(Vec::new()) };
}
/// ceil of the nucleus fast path: the ordered prefix selected before falling
/// back to sorting the tail.
const TOP_M: usize = 1024;

/// Total order for every selection and sort: scaled logit descending, then id
/// ascending - exactly what the old stable sort over ascending-id candidates
/// produced. `s` is finite for every entry, so `partial_cmp` is a total order.
fn by_score(a: &(f32, u32), b: &(f32, u32)) -> std::cmp::Ordering {
    b.0.partial_cmp(&a.0)
        .unwrap_or(std::cmp::Ordering::Equal)
        .then(a.1.cmp(&b.1))
}
```

Algorithm inside `SCRATCH.with(|cell| ...)`, after the greedy early return:

1. **Fill + max** (one pass): skip entries that are not finite (`-inf` is the
   prohibition mask; NaN never occurs in real logits but is dropped here too),
   `s = l / temp` (division, not multiply by reciprocal, to keep the scaling
   bit-identical to today), track `max`, push `(s, id as u32)`. Empty -> `None`.
2. **Normaliser** (one pass, no storage):
   `total = sum over pairs of (s - max).exp() as f64`. (Summed in id order;
   today's is summed in sorted order, so the last bits - and only a knife-edge
   top-p boundary - can differ. Documented.)
3. **No-truncation fast path**: when `top_k == 0 || top_k >= pairs.len()` and
   `!(top_p > 0.0 && top_p < 1.0)` there is no cut and no ordering requirement:
   `r = rng.next_f64() * total`, then walk `pairs` in id order, subtracting
   `(s - max).exp() as f64` until `r <= 0` (fall through to the last candidate
   on float underflow). No sort, one RNG draw.
4. **Ordered path** (top-k or top-p active):
   - `cap = if top_k > 0 && top_k < pairs.len() { top_k } else { pairs.len() }`.
   - if `cap < pairs.len()`: `pairs.select_nth_unstable_by(cap, by_score)` then
     `pairs.truncate(cap)` - O(n), and the candidate set is now exactly the top
     `cap` by `by_score` (today's `cand.truncate(top_k)` leaves the same set).
     `by_score` is a total order, so the unstable selection is deterministic.
   - `m = cap.min(TOP_M)`; if `m < cap`,
     `pairs[..cap].select_nth_unstable_by(m, by_score)` (so `pairs[..m]` holds
     the top `m`), then `pairs[..m].sort_unstable_by(by_score)`.
   - top-p cut (only when `top_p` is in `(0, 1)`): `target = top_p as f64 * total`;
     walk `i = 0..cap`, taking the sorted prefix and, on reaching `i == m` with
     the target not reached, first `pairs[m..cap].sort_unstable_by(by_score)`.
     Accumulate `cum += (s - max).exp() as f64`; `keep = i + 1` at the first
     `cum >= target`. (The prefix is sorted either way; sorting the tail is the
     rare fallback when the nucleus exceeds `TOP_M` candidates.) Without a
     top-p cut `keep = cap`.
   - `kept` = `cum` summed over the `keep` entries (the old code's `kept` is the
     same sum over the kept prefix); `r = rng.next_f64() * kept`; walk the
     ordered `keep` entries subtracting `(s - max).exp() as f64` until
     `r <= 0` (fall through to the last kept id).
5. Every sampled call consumes exactly one `rng.next_f64()` draw in every
   branch - `deterministic_given_seed` and `sampling_actually_uses_the_rng`
   rely on it.

Tests to add: top-p cut inside the `TOP_M` prefix equals a reference full-sort
implementation on the same distribution; top-p cut requiring the tail fallback
(nucleus > 1024 tokens, e.g. 5000 uniform logits with `top_p = 0.99`) equals the
reference; `top_k > TOP_M` keeps the right set; ties at the truncation boundary
go to the lower id; all-`-inf` and empty input still return `None`; `sample`
with `temp <= 0` equals `argmax`.

## Step 4 - out of scope

The 993 KB `to_vec()` in `forward_token`'s tail (38 us) stays. Removing it means
either a borrowed logits view on the `Backend` trait (touches the CPU backend,
`main.rs`, `server.rs`, and the interior-mutability lifetime of the pinned
staging) or moving the greedy decision into the backend (device argmax + a
4-byte D2H, which also removes the 1 MB logits D2H from the end of the token).
At 0.4% of a GPU0 token that is not worth the API churn now; record it as a
follow-up.

## Expected effect

| item | before | after |
|---|---:|---:|
| greedy boundary gap | 430 us | ~110 us |
| greedy `sample_step` | 350-390 us in situ | ~65 us |
| sampled `sample_step` | 9.1 ms | ~1.7 ms (fill 0.3 + exp sum 0.65 + select 0.7 + sort) |
| GPU0 250-token warm decode | 97 tok/s | ~100 tok/s (+3%) |
| GPU1 250-token warm decode | 42.8 tok/s | ~43.4 tok/s (+1.3%) |

## Validation

1. `cargo fmt`; `cargo clippy --all-targets --release -- -D warnings` and
   `cargo clippy --all-targets --release --features nvidia -- -D warnings`.
2. `cargo test --release --lib` (sampler tests above).
3. `BACKEND=nvidia scripts/parity.sh` on GPU0 and GPU1: greedy output must stay
   token-exact vs golden (the sampler change cannot alter the argmax of any
   finite logit vector).
4. nsys boundary-gap check (the acceptance metric), GPU0, 250 tokens:

   ```python
   import sqlite3, statistics
   db = sqlite3.connect("/tmp/ns.sqlite"); c = db.cursor()
   names = dict(c.execute("select id,value from StringIds"))
   ker = c.execute("select start,end,demangledName from CUPTI_ACTIVITY_KIND_KERNEL order by start").fetchall()
   marks = [(s, e) for s, e, d in ker if "mark_done" in names.get(d, "")]
   gaps = []
   for s, e in marks[:-1]:
       nxt = [s2 for s2, e2, d2 in ker if s2 >= e][0]
       gaps.append((nxt - e) / 1e3)
   print("gap us: mean %.1f p50 %.1f p90 %.1f" % (
       statistics.mean(gaps), statistics.median(gaps),
       sorted(gaps)[len(gaps) * 9 // 10]))
   ```

   Capture with:
   `CUDA_VISIBLE_DEVICES=0 nsys profile -o /tmp/ns -t cuda ./target/release/inferram generate --weights "$W" --engram "$E" --backend nvidia --expert-profile /tmp/prof.bin --prompt "$P" --max-tokens 250 --temp 0 --quiet`
   then `nsys export -t sqlite -o /tmp/ns.sqlite /tmp/ns.nsys-rep`.
   Pass: mean gap <= 150 us.
5. Same-session alternating A/B, 250-token warm profile, `/tmp/inferram_before`
   staged from the previous commit vs the new build, 3 runs per card:
   expect GPU0 ~+3%, GPU1 ~+1.3%.
6. Optional sanity for temp > 0: run the server (or CLI) with `--temp 0.8
   --top-k 40 --top-p 0.95` and confirm the per-token wall time drops by the
   ~7 ms the sampler gave back.

## Files touched

- `src/sampler.rs` - `argmax`, `sample_step`, `sample` + tests.
- `dev/plans/nvidia-backend-plan.md` - one tracker sentence with the measured
  result (committed with the implementation, per project policy).

## Open questions

1. `argmax`/`sample` will treat NaN and `-inf` as non-candidates in all
   positions (today a NaN at index 0 wins and `sample` keeps NaN as a candidate).
   Real logits never contain NaN; ok to make this the documented rule?
2. In the sampled path the no-truncation fast path draws in id order rather than
   sorted order, so for a fixed seed a `temp > 0` run produces different tokens
   than the previous build (identical distribution, deterministic within the
   build). Ok?
3. Keep the 993 KB logits `to_vec` (38 us) out of this pass (Step 4), or also
   change the `Backend::forward` API now?

## Result (implemented)

All three steps landed; the two open decisions above were answered "yes, yes,
keep `to_vec` out of scope".

**Boundary gap** (nsys, GPU0, 250-token warm profile, GPU0 - pre vs post):

| metric | before | after |
|---|---:|---:|
| boundary gap mean | 450.6 us | **125.2 us** |
| boundary gap p50 | 426.5 us | **103.2 us** |
| boundary gap p90 | 485.5 us | **169.4 us** |
| mean token span | 11.11 ms | **10.72 ms** |

The acceptance target (mean <= 150 us) is met.

**Sampler microbench** (248 320 logits, release build, temporary test removed
after measuring): `argmax` 137 us -> **61 us**, greedy `sample_step` 137 -> 61 us,
sampled `sample_step(temp 0.8, top_k 40, top_p 0.95)` ~6.8-9.1 ms -> **1.85-2.08
ms**, `to_vec` 16-29 us (unchanged).

One implementation note: the plan's four-lane loop with an inner `for j in
0..LANES` did **not** unroll (137 us - no better than the scalar loop). The
shipped version is explicitly unrolled over `as_chunks::<4>()` with four local
`(value, index)` pairs (61 us).

**Same-session alternating A/B** (`/tmp/inferram_scratch` = commit b793725 vs
the sampler build):

| case | before | after | delta |
|---|---|---|---:|
| GPU0 greedy 250 warm | 97.23 / 96.73 / 97.23 | **101.00 / 100.52 / 100.77** | **+4.0%** |
| GPU1 greedy 250 warm | 43.32 / 42.56 / 42.58 | **43.16 / 43.18 / 43.09** | ~+1% |
| GPU0 temp 0.8 k40 p0.95, 128 tok | 46.7 / 58.7 | **82.46 / 82.41** | **~1.5-1.8x** |
| GPU1 temp 0.8 k40 p0.95, 128 tok | 29.6 / 35.0 | **41.38 / 41.47** | **~1.3x** |

**Validation:** fmt; clippy `-D warnings` (default and `--features nvidia`);
lib tests 105 passed; `streaming_decode` 4; `nvidia_forward` 3 on GPU0 and GPU1;
`parity.sh` token-exact on GPU0 and GPU1; nsys boundary-gap check above.

**Residual gap** (~103 us p50): ~61 us `argmax` + ~16-29 us `to_vec` + ~15 us
of loop/`forward_token` head work (launch of the first two kernels, token-open
bookkeeping). Removing `to_vec` (38 us) stays out of scope as planned: it needs
a borrowed logits view on the `Backend` trait or a device-side argmax (which
would also drop the 1 MB logits D2H).
