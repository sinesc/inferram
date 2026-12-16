# GPU backend preparation plan (backend::cpu / backend::nvidia)

Goal: restructure the engine so compute backends live behind a common trait, with the
existing CPU code in `backend::cpu` and a stub `backend::nvidia` module ready for a real
CUDA implementation later. No live backend switching, no multi-backend runs - one backend
per process, selected once at startup.

## Research findings: NVIDIA/cuda-rust (verified 2026-12-16 on the dev machine)

- The crates on crates.io named for NVIDIA's project are **`cuda-bindings`, `cuda-core`,
  `cuda-async`** (repo github.com/NVIDIA/cuda-rust, v0.5.1 published 2026-12-08, MSRV
  1.89 - dev toolchain is 1.98.1). Beware: the crates.io crate literally named `cuda`
  is an unrelated 2019 project (peterhj/libcuda) - do NOT use it.
- Smoke test PASSED in this container: `cuda-bindings` builds from source via bindgen
  (requires **libclang** at build time; installed `libclang-dev` via apt), loads libcuda
  dynamically at runtime, and `cuda-core`'s `Context::new(1)` created a context on the
  free RTX 4060 Ti (compute capability 8.9) and completed a 1 MiB host-to-device copy.
  Driver 595.99.02, CUDA 13.2 toolkit at /usr/local/cuda-13.2.
- Conclusion: **usable** for the real GPU work later. The project itself is an
  "early-stage research project" per its README, so pin versions and expect API churn.
  Device-side kernels would come from the repo's `cuda-oxide` (SIMT) or `cutile-rs`
  (Tile) models; nothing in this plan depends on that choice.
- Decision: do NOT add any cuda crate dependency in this refactor. The nvidia backend
  is a stub; the dependency (likely `cuda-core`, optionally gated behind a cargo
  feature `nvidia`) gets added when the real implementation starts. This keeps the
  default build free of bindgen/libclang.

## Module layout after the refactor

Moved (CPU-specific compute code):

| old | new |
|---|---|
| `src/model.rs` | `src/backend/cpu/model.rs` |
| `src/kernels.rs` | `src/backend/cpu/kernels.rs` |
| `src/simd.rs` | `src/backend/cpu/simd.rs` |
| `src/gdn_wy.rs` | `src/backend/cpu/gdn_wy.rs` |

Stay shared at the crate root (backends may use them; no shared module may reference a
backend module):

`arch.rs`, `dequant.rs`, `gguf.rs`, `pool.rs` (generic thread pool), `sampler.rs`,
`server.rs`, `template.rs`, `tokenizer.rs`, `unicode_tables.rs`, plus new
`backend/mod.rs` (trait + factory) and `backend/nvidia/mod.rs` (stub).

`src/lib.rs`: drop `pub mod model/kernels/simd/gdn_wy`, add `pub mod backend`.
No compatibility re-exports at the crate root - test/src call sites get updated to the
new paths (mechanical).

## The common interface (src/backend/mod.rs)

```rust
//! Compute backends. One backend per process; selected at startup, never switched.

use std::path::Path;
use crate::arch::Arch;
use crate::model::ModelError; // moved: crate::backend::cpu::model::ModelError

pub type R<T> = Result<T, ModelError>; // reuse ModelError as the crate-wide backend error

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BackendKind { Cpu, Nvidia }

impl BackendKind {
    pub fn parse(s: &str) -> R<Self> { /* "cpu" | "nvidia", else err with both names */ }
}

/// Backend-specific decode state (KV/GDN/PLE on CPU; device buffers + streams later).
pub trait BackendSession: std::any::Any + Send {
    fn reset(&mut self);
}

pub trait Backend: Send + Sync {
    fn kind(&self) -> BackendKind;
    fn arch(&self) -> &Arch;
    fn prefill_batch(&self) -> usize;
    fn set_prefill_batch(&mut self, n: usize);
    /// Allocate fresh decode state for a `cap`-token session (validates cap
    /// against arch.context_length like Session::new does today).
    fn new_session(&self, cap: usize) -> R<Box<dyn BackendSession>>;
    /// Run `tokens` (non-empty), advancing session state; returns logits of the last token.
    fn forward(&self, sess: &mut dyn BackendSession, tokens: &[u32]) -> R<Vec<f32>>;
}

/// Factory: construct and load the weights for `kind`. Weights placement
/// (mmap vs device upload) is backend-internal.
pub fn load(kind: BackendKind, trunk: &Path, engram: Option<&Path>) -> R<Box<dyn Backend>> {
    match kind {
        BackendKind::Cpu => Ok(Box::new(crate::backend::cpu::model::Model::open(trunk, engram)?)),
        BackendKind::Nvidia => crate::backend::nvidia::open(trunk, engram),
    }
}
```

`src/backend/cpu/mod.rs` declares the moved submodules; `src/backend/nvidia/mod.rs` holds
the stub.

### CPU impl: trait on the existing `Model`, inherent methods untouched

The CPU backend needs no wrapper struct. `Model` keeps its inherent
`open`/`forward(&mut Session, ...)`/`Session::new` API (all existing tests keep working
against the concrete types, only import paths change), and gains a trait impl that
downcasts through the session's `Any` supertrait:

```rust
// in backend/cpu/model.rs
impl crate::backend::Backend for Model {
    fn kind(&self) -> BackendKind { BackendKind::Cpu }
    fn arch(&self) -> &Arch { &self.arch }
    fn prefill_batch(&self) -> usize { self.prefill_batch }
    fn set_prefill_batch(&mut self, n: usize) { self.prefill_batch = n.max(1); }
    fn new_session(&self, cap: usize) -> R<Box<dyn crate::backend::BackendSession>> {
        Ok(Box::new(Session::new(&self.arch, cap)?))
    }
    fn forward(&self, sess: &mut dyn BackendSession, tokens: &[u32]) -> R<Vec<f32>> {
        let s = sess.downcast_mut::<Session>()
            .ok_or_else(|| ModelError("cpu backend: wrong session type".into()))?;
        Model::forward(self, s, tokens)
    }
}
```

`Session` gains `impl BackendSession for Session { fn reset(&mut self) { ... } }`
(wrapping the existing inherent `reset`).

### NVIDIA stub (src/backend/nvidia/mod.rs)

A real module with a clear failure, not dead code:

```rust
//! NVIDIA CUDA backend - STUB. Tracks github.com/NVIDIA/cuda-rust
//! (cuda-bindings / cuda-core / cuda-async, v0.5.x). The real implementation
//! will upload quantized weights to device memory and run the forward pass on
//! GPU; see dev/plans/backend-gpu-plan.md for the research findings.

use std::path::Path;
use crate::backend::{Backend, BackendKind, BackendSession, R};

pub struct NvidiaBackend;

pub fn open(_trunk: &Path, _engram: Option<&Path>) -> R<Box<dyn Backend>> {
    Err(crate::backend::cpu::model::ModelError(
        "nvidia backend is a stub (not implemented yet); use --backend cpu".into(),
    ))
}

// compile-checked shape of the future impl; every method errors out for now
impl Backend for NvidiaBackend {
    fn kind(&self) -> BackendKind { BackendKind::Nvidia }
    fn arch(&self) -> &crate::arch::Arch {
        unreachable!("stub backend never loads")
    }
    fn prefill_batch(&self) -> usize { 256 }
    fn set_prefill_batch(&mut self, _n: usize) {}
    fn new_session(&self, _cap: usize) -> R<Box<dyn BackendSession>> {
        Err(crate::backend::cpu::model::ModelError("nvidia backend is a stub".into()))
    }
    fn forward(&self, _sess: &mut dyn BackendSession, _tokens: &[u32]) -> R<Vec<f32>> {
        Err(crate::backend::cpu::model::ModelError("nvidia backend is a stub".into()))
    }
}
```

Unit test in the same file: `backend::load(BackendKind::Nvidia, ...)` fails with a
message containing "stub"; `BackendKind::parse` round-trips; `NvidiaBackend::new_session`
errors.

## Call-site changes

`src/main.rs` (forward / generate / serve):
- Add `--backend <cpu|nvidia>` (default `cpu`) next to the existing `--ctx`-style option
  parsing; `BackendKind::parse` rejects unknown values with a usage error.
- Replace `inferram::model::Model::open(Path::new(&weights), ...)` (3 sites) with
  `inferram::backend::load(kind, Path::new(&weights), engram...)`.
- `model.prefill_batch = n.max(1)` -> `model.set_prefill_batch(n)`.
- `model.arch.clone()` -> `model.arch().clone()`.
- Session creation `Session::new(&arch, ctx)` -> `model.new_session(ctx)` (the worker
  thread in `serve` and the generate/forward paths all hold the boxed backend;
  `Backend: Send + Sync` makes the thread move legal).
- Session usage: keep `Box<dyn BackendSession>`; `sess.reset()` and
  `model.forward(sess.as_mut(), &ids)` go through the trait.
- Update `use` paths (`inferram::model` -> `inferram::backend::cpu::model` etc.) and the
  usage/help text (add the `--backend` line; mention `nvidia (stub)`).

`src/server.rs`:
- `run(cfg, model: Model, ...)` -> `run(cfg, model: Box<dyn Backend>, ...)`;
  `generate_job(model: &dyn Backend, sess: &mut dyn BackendSession, ...)`.
- Worker thread: `model.new_session(cfg.ctx)` instead of `Session::new(&model.arch, ...)`.
- Keep everything else (channels, HTTP, streaming) unchanged.

Tests (path updates only, mechanical sed + manual touch-ups):
- `inferram::model` -> `inferram::backend::cpu::model` (forward_real, long_ctx,
  model_structure, qsa_bench), `inferram::kernels`/`simd`/`gdn_wy` ->
  `inferram::backend::cpu::*` (kernels_bench, matmul_real, mmap_bench, moe_axpy,
  qsa_bench). Concrete `Model`/`Session` usage inside tests is unchanged.

## Tasks

- T1. `git mv` the four files into `src/backend/cpu/`, create `src/backend/mod.rs`
  (trait + `BackendKind` + factory) and `src/backend/cpu/mod.rs`; update `lib.rs`;
  fix all `crate::`/`inferram::` paths in src + tests so the tree compiles.
- T2. Add the `Backend`/`BackendSession` impls (cpu model + session, nvidia stub with
  unit tests).
- T3. Route main.rs + server.rs through the factory/trait; add `--backend` to
  forward/generate/serve; update help text.
- T4. Verification:
  - `cargo build --release`, `cargo clippy --all-targets -- -D warnings`, `cargo fmt --check`.
  - `cargo test --release` default suite (gated real-model tests stay gated; budget 5 min).
  - CLI smoke: `inferram generate --backend nvidia ...` exits with the stub error
    before any heavy work; `--backend bogus` is rejected; `gguf-info`/`tokenize`
    unaffected.
  - 3 short parity goldens (scripts/parity.sh default mode, ~5 min) - a pure move must
    leave outputs byte-identical.
- T5. README: one short paragraph on the backend layout + `--backend` flag; note the
  nvidia stub. Commit plan + implementation together.

## Out of scope

- Any real CUDA code, kernel model choice (cuda-oxide vs cutile-rs), weight upload,
  GPU sessions, or the `cuda-*` crate dependency - next plan once this lands.
- Multi-backend / hot-switching, per-request backend selection.
- Moving shared modules (dequant stays CPU-side elementwise decode for now; a GPU
  backend will likely dequantize on device for the big tensors).

## Resolved questions

1. `--backend` is a CLI flag only - no `INFERRAM_BACKEND` env var (user decision).
2. libclang is required by `cuda-bindings` itself (bindgen generates the FFI bindings from
   the CUDA headers at build time), not something we add on top. User accepted; the cuda
   crates will land behind an optional `nvidia` feature so CPU builds stay clean.

## Status

DONE (this commit): module split, trait + factory, `--backend` flag on
forward/generate/serve, nvidia stub with unit tests. Verification: release build,
clippy `-D warnings`, fmt, full default test suite, 3 short parity goldens
byte-identical, CLI smoke (stub + bad-backend errors).