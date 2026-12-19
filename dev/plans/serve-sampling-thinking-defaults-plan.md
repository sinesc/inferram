# serve: sampling + thinking defaults at launch

## Goal

`inferram serve` currently rejects `--temp` (and every other sampling / thinking
knob) with `serve: unknown argument --temp`. These values *are* settable per
request (`temperature`, `top_k`, `top_p`, `seed`, `max_tokens`, and
`chat_template_kwargs.{enable_thinking,reasoning_effort,preserve_thinking}`),
but a client that omits them falls back to hard-coded server defaults (greedy,
no top-k/p, `max_tokens_default: 256`, thinking left to the template).

Add server-launch defaults for the typical sampling parameters and the thinking
options so an operator can pin them once at launch. Per-request fields keep
winning over the server defaults. Bad launch values are rejected at startup, and
the bundled web UI reflects the effective defaults.

## Current state (what exists today)

- `cmd_serve` (`src/main.rs`) parses: `--weights --engram --host --port --ctx
  --prefill-batch --backend --vram-reserve-mib --expert-profile --expert-prefill
  --model --threads --no-prefix-cache`. Anything else -> `serve: unknown argument`.
- `ServerConfig` (`src/server.rs`) carries `host, port, model_name, ctx,
  max_tokens_default, prefix_cache`. `max_tokens_default` is hard-coded to `256`
  in `cmd_serve`.
- `job_params` (`src/server.rs`) reads per-request `temperature` (default `0.0`),
  `top_k` (`0`), `top_p` (`1.0`), `max_tokens`/`max_completion_tokens`
  (`cfg.max_tokens_default`), `stop`, `seed` (`0`).
- Thinking: `serve_connection` reads `chat_template_kwargs.enable_thinking` and
  `chat_template_kwargs.reasoning_effort` per request; absent -> `None` -> the
  template picks its own default (effort `high`). `preserve_thinking` is hard-coded
  to `None` (template default `true`).
- `generate` already has `--temp --top-k --top-p --seed --max-tokens --effort
  --enable-thinking --preserve-thinking`; `serve` is the gap.
- The sampler (`src/sampler.rs`) supports exactly `temp`, `top_k`, `top_p`
  (no min-p / penalties). `temp <= 0` is greedy, `top_k == 0` disables top-k,
  `top_p >= 1` (or `<= 0`) disables nucleus.
- `template::normalize_thinking_controls(enable_thinking, reasoning_effort)` is
  the single source of truth for the thinking-mode/effort pair and rejects
  conflicts (`true`+`off`, `false`+non-`off`) and unknown effort levels. It is
  currently private.
- `Message::from_value` accepts `reasoning_content`/`reasoning`, and the bundled
  web UI echoes assistant `reasoning_content` back into history, so
  `preserve_thinking` is meaningful for web-UI traffic (it strips prior reasoning
  blocks from turns before the last user message).
- No seed env var exists today (`INFERRAM_SEED` is unused).

## Design decisions (resolved)

1. **New `serve` arguments** (names mirror `generate`):
   `--temp <T>` (default `0.0`), `--top-k <K>` (`0`), `--top-p <P>` (`1.0`),
   `--max-tokens <N>` (`256`, replaces the hard-coded `max_tokens_default`),
   `--enable-thinking true|false`, `--effort <LEVEL>`
   (`xhigh|high|low|off`), `--preserve-thinking true|false`.
2. **No `--seed` argument.** The per-request `seed` field still works. The
   server-wide default seed is set with `INFERRAM_SEED` (a debug/test
   reproducibility knob, read by `cmd_serve`, documented in
   `dev/doc/env-vars.md`), default `0` = current behaviour.
3. **Precedence:** a per-request field overrides the server default; an absent
   (or `null`) request field uses the server default. This is the existing
   `num_field`/`int_field`/`max_tokens_field` behaviour with the server value as
   the fallback instead of a literal; thinking is merged field-by-field.
4. **Thinking merge is per-field:** `chat_template_kwargs.{enable_thinking,
   reasoning_effort,preserve_thinking}` override the corresponding server
   defaults. The merged `(enable_thinking, reasoning_effort)` pair is handed to
   `ChatOpts` and validated by the template, so a conflicting pair becomes a
   `400` with the template's message (no new error path). `preserve_thinking` is
   an independent bool, not part of the conflict check.
5. **Reject bad launch values** (a bad default persists for every request):
   `--temp` must be `>= 0` (rejects negatives and NaN), `--top-p` must be in
   `[0, 1]`, `--max-tokens` must be `>= 1` (a `0` default would break
   `clamp_max_tokens`), and the thinking defaults are validated with
   `normalize_thinking_controls` at startup (catches `--enable-thinking false
   --effort high` and unknown `--effort` levels before serving). Per-request
   values stay permissive like the sampler (no range validation on the API).
6. **`stop` stays per-request only** - stop sequences are conversation-specific.
7. **Web UI reflects the defaults:** a new `GET /v1/defaults` returns the
   effective sampling/thinking defaults, and the UI seeds its controls from it
   on load. There is no preserve-thinking control in the UI (it is a
   history-rendering knob); the server default applies to UI traffic since the
   UI does not send that kwarg.

## Implementation

### 1. `ServerConfig` - add the default fields (`src/server.rs`)

```rust
#[derive(Clone)]
pub struct ServerConfig {
    pub host: String,
    pub port: u16,
    pub model_name: String,
    pub ctx: usize,
    pub max_tokens_default: usize,
    pub prefix_cache: bool,
    // server-launch defaults; a request field overrides these
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub seed: u64,
    pub enable_thinking: Option<bool>,
    pub reasoning_effort: Option<String>,
    pub preserve_thinking: Option<bool>,
}
```

All new fields are `Clone`, so the derive still holds.

### 2. `cmd_serve` - parse, validate, wire (`src/main.rs`)

Add locals next to the existing ones (seed comes from the env var, not a flag):

```rust
let mut temp: f32 = 0.0;
let mut top_k: usize = 0;
let mut top_p: f32 = 1.0;
let mut max_tokens: usize = 256;
let mut enable_thinking: Option<bool> = None;
let mut effort: Option<String> = None;
let mut preserve_thinking: Option<bool> = None;
let seed: u64 = std::env::var("INFERRAM_SEED")
    .ok()
    .and_then(|s| s.parse().ok())
    .unwrap_or(0);
```

Add match arms (copy the `generate` arms verbatim, keeping the `ERROR:` prefix):
`--temp` (f32), `--top-k` (usize), `--top-p` (f32), `--max-tokens` (usize),
`--enable-thinking` (true/false), `--effort` (string), `--preserve-thinking`
(true/false).

After parsing (after the `--weights` required check, before `backend::load`),
validate the launch defaults:

```rust
// a bad default persists for every request, so fail at launch
if !(temp >= 0.0) {
    eprintln!("serve: --temp must be >= 0 (0 = greedy)");
    return ExitCode::FAILURE;
}
if !(0.0..=1.0).contains(&top_p) {
    eprintln!("serve: --top-p must be between 0 and 1");
    return ExitCode::FAILURE;
}
if max_tokens == 0 {
    eprintln!("serve: --max-tokens must be >= 1");
    return ExitCode::FAILURE;
}
if let Err(e) =
    inferram::template::normalize_thinking_controls(enable_thinking, effort.as_deref())
{
    eprintln!("serve: {}", e);
    return ExitCode::FAILURE;
}
```

Replace the config construction (`max_tokens_default: 256` -> the parsed value):

```rust
let cfg = inferram::server::ServerConfig {
    host,
    port,
    model_name,
    ctx,
    max_tokens_default: max_tokens,
    prefix_cache,
    temperature: temp,
    top_k,
    top_p,
    seed,
    enable_thinking,
    reasoning_effort: effort,
    preserve_thinking,
};
```

### 3. `job_params` - use the config as the fallback (`src/server.rs`)

```rust
fn job_params(body: &Value, cfg: &ServerConfig) -> Result<JobParams, (u16, String)> {
    Ok(JobParams {
        stream: body.get("stream").and_then(|s| s.as_bool()).unwrap_or(false),
        temperature: num_field(body, "temperature", cfg.temperature as f64)? as f32,
        top_k: int_field(body, "top_k", cfg.top_k as u64)? as usize,
        top_p: num_field(body, "top_p", cfg.top_p as f64)? as f32,
        max_tokens: max_tokens_field(body, cfg)?,
        stop: parse_stop(body.get("stop")),
        seed: body
            .get("seed")
            .filter(|v| !v.is_null())
            .and_then(|v| v.as_u64())
            .unwrap_or(cfg.seed),
    })
}
```

`max_tokens_field` already falls back to `cfg.max_tokens_default`, so it needs
no change.

### 4. Thinking merge - extract a testable helper (`src/server.rs`)

Replace the inline `chat_template_kwargs` parsing in `serve_connection` (the
`let kws = ...` / `enable_thinking` / `reasoning_effort` block) with a helper:

```rust
/// Resolve the thinking options for a chat request: `chat_template_kwargs` win,
/// the server defaults fill the gaps. The (enable_thinking, effort) pair is
/// validated by the template, so a conflict becomes a 400 downstream.
fn resolve_thinking(
    body: &Value,
    cfg: &ServerConfig,
) -> Result<(Option<bool>, Option<String>, Option<bool>), (u16, String)> {
    let kws = body.get("chat_template_kwargs");
    let kw = |key: &str| -> Option<Value> {
        kws.and_then(|k| k.get(key)).filter(|v| !v.is_null()).cloned()
    };
    let enable_thinking = match kw("enable_thinking") {
        Some(Value::Bool(b)) => Some(b),
        Some(_) => return Err((400, "enable_thinking must be a boolean".into())),
        None => cfg.enable_thinking,
    };
    let reasoning_effort = match kw("reasoning_effort") {
        Some(Value::String(s)) => Some(s),
        Some(_) => return Err((400, "reasoning_effort must be a string".into())),
        None => cfg.reasoning_effort.clone(),
    };
    let preserve_thinking = match kw("preserve_thinking") {
        Some(Value::Bool(b)) => Some(b),
        Some(_) => return Err((400, "preserve_thinking must be a boolean".into())),
        None => cfg.preserve_thinking,
    };
    Ok((enable_thinking, reasoning_effort, preserve_thinking))
}
```

Call site inside the `is_chat` branch:

```rust
let (enable_thinking, reasoning_effort, preserve_thinking) = match resolve_thinking(&body, cfg) {
    Ok(v) => v,
    Err((code, msg)) => {
        let body = error_body(&msg);
        return respond_json(&mut stream, code, &body);
    }
};
let opts = ChatOpts {
    add_generation_prompt: true,
    enable_thinking,
    reasoning_effort,
    preserve_thinking,
};
```

### 5. Expose the validator (`src/template.rs`)

Change `fn normalize_thinking_controls` to `pub fn normalize_thinking_controls`
so `cmd_serve` can reuse the exact conflict/effort validation.

### 6. `GET /v1/defaults` + web-UI seeding (`src/server.rs`, `webui/index.html`)

Add the route to `serve_connection`'s static routes:

```rust
("GET", "/v1/defaults") => {
    let body = json!({
        "temperature": cfg.temperature,
        "top_k": cfg.top_k,
        "top_p": cfg.top_p,
        "seed": cfg.seed,
        "max_tokens": cfg.max_tokens_default,
        "enable_thinking": cfg.enable_thinking,
        "reasoning_effort": cfg.reasoning_effort,
        "preserve_thinking": cfg.preserve_thinking,
    });
    return respond_json(&mut stream, 200, &body);
}
```

Add to `webui/index.html` next to the existing `/v1/models` fetch (seed the
controls the UI exposes; there is no preserve-thinking control):

```js
fetch("/v1/defaults").then(r => r.json()).then(d => {
  if (typeof d.temperature === "number") document.getElementById("temp").value = d.temperature;
  if (typeof d.top_p === "number") document.getElementById("top-p").value = d.top_p;
  if (typeof d.top_k === "number") document.getElementById("top-k").value = d.top_k;
  if (typeof d.max_tokens === "number") document.getElementById("max-tokens").value = d.max_tokens;
  if (typeof d.enable_thinking === "boolean") document.getElementById("thinking").checked = d.enable_thinking;
}).catch(() => {});
```

The UI still sends its (now default-seeded) values explicitly, so launch
defaults are both shown and effective; editing a control overrides as usual.

### 7. Usage + help text (`src/main.rs`)

Extend the `serve` usage line with
`[--temp T] [--top-k K] [--top-p P] [--max-tokens N] [--enable-thinking B] [--effort L] [--preserve-thinking B]`
(matching how `generate` lists its sampling flags), and add a line to the
`serve` help block noting that sampling/thinking defaults can be set at launch
and are overridden per request.

### 8. Docs

`doc/cli-arguments.md` - add to the `serve` table:

| Argument | Default | Description |
|---|---|---|
| `--temp <T>` | `0.0` | Default temperature for requests that omit `temperature`. `0` = greedy. |
| `--top-k <K>` | `0` | Default top-k; `0` disables. |
| `--top-p <P>` | `1.0` | Default top-p (nucleus); `1.0` disables. Must be in `[0, 1]`. |
| `--max-tokens <N>` | `256` | Default completion budget when a request omits `max_tokens`/`max_completion_tokens`. Must be `>= 1`. |
| `--enable-thinking true\|false` | *(template default)* | Default thinking mode for chat requests. |
| `--effort <LEVEL>` | *(template default)* | Default reasoning effort (`xhigh`/`high`/`low`/`off`). |
| `--preserve-thinking true\|false` | `true` | Default: keep prior thinking blocks in the history. |

Add a "Defaults and precedence" note: per-request fields override these; bad
launch values are rejected at startup; a conflicting `enable_thinking`/
`reasoning_effort` pair is rejected (at launch for the defaults, with a `400` for
a request). Seed is not a launch flag: the per-request `seed` field sets it, and
`INFERRAM_SEED` pins the server-wide default (see below).

`dev/doc/env-vars.md` - add a row (Debugging & profiling section):

| Variable | Default | Effect |
|---|---|---|
| `INFERRAM_SEED=<N>` | `0` | Default RNG seed for `serve` (reproducibility hook). A per-request `seed` still overrides it. |

### 9. Tests (`src/server.rs` `mod tests`)

- Update the `cfg(ctx)` helper to fill the new fields with neutral values
  (`temperature: 0.0, top_k: 0, top_p: 1.0, seed: 0, enable_thinking: None,
  reasoning_effort: None, preserve_thinking: None`) so existing tests compile.
- New tests:

```rust
#[test]
fn job_params_use_server_defaults_when_request_omits_them() {
    let c = ServerConfig {
        host: "127.0.0.1".into(), port: 0, model_name: "test".into(),
        ctx: 16384, max_tokens_default: 256, prefix_cache: true,
        temperature: 0.8, top_k: 40, top_p: 0.95, seed: 7,
        enable_thinking: None, reasoning_effort: None, preserve_thinking: None,
    };
    let p = job_params(&json!({}), &c).unwrap();
    assert_eq!(p.temperature, 0.8);
    assert_eq!(p.top_k, 40);
    assert_eq!(p.top_p, 0.95);
    assert_eq!(p.seed, 7);
    assert_eq!(p.max_tokens, 256);
}

#[test]
fn job_params_request_overrides_server_defaults() {
    let c = ServerConfig {
        host: "127.0.0.1".into(), port: 0, model_name: "test".into(),
        ctx: 16384, max_tokens_default: 256, prefix_cache: true,
        temperature: 0.8, top_k: 40, top_p: 0.95, seed: 7,
        enable_thinking: None, reasoning_effort: None, preserve_thinking: None,
    };
    let p = job_params(
        &json!({"temperature": 0.2, "top_k": 5, "top_p": 0.5, "seed": 3, "max_tokens": 64}),
        &c,
    ).unwrap();
    assert_eq!(p.temperature, 0.2);
    assert_eq!(p.top_k, 5);
    assert_eq!(p.top_p, 0.5);
    assert_eq!(p.seed, 3);
    assert_eq!(p.max_tokens, 64);
}

#[test]
fn resolve_thinking_merges_request_over_server_defaults() {
    let c = ServerConfig {
        host: "127.0.0.1".into(), port: 0, model_name: "test".into(),
        ctx: 16384, max_tokens_default: 256, prefix_cache: true,
        temperature: 0.0, top_k: 0, top_p: 1.0, seed: 0,
        enable_thinking: Some(false), reasoning_effort: Some("low".into()),
        preserve_thinking: Some(true),
    };
    // request omits everything -> server defaults
    assert_eq!(
        resolve_thinking(&json!({}), &c).unwrap(),
        (Some(false), Some("low".to_string()), Some(true))
    );
    // request overrides enable_thinking + preserve_thinking, effort stays
    let (et, re, pt) = resolve_thinking(
        &json!({"chat_template_kwargs": {"enable_thinking": true, "preserve_thinking": false}}),
        &c,
    ).unwrap();
    assert_eq!(et, Some(true));
    assert_eq!(re, Some("low".to_string()));
    assert_eq!(pt, Some(false));
    // wrong type -> 400
    assert!(resolve_thinking(
        &json!({"chat_template_kwargs": {"enable_thinking": "yes"}}),
        &c
    ).is_err());
}
```

## Verification

- `cargo build` + `cargo test` (unit tests above; no model needed).
- `cargo clippy` + `cargo fmt --check`.
- Manual (the originally failing command): `inferram serve --weights ... --temp 1
  --top-k 20 --top-p 0.95` starts; a request omitting `temperature` samples at
  temp 1, a request sending `"temperature": 0` is greedy.
- Manual validation: `--top-p 1.5`, `--temp -1`, `--max-tokens 0` exit at launch
  with the respective messages; `--enable-thinking false --effort high` exits
  with the conflict message; `--effort bogus` exits with the unsupported-effort
  message.
- Manual: `INFERRAM_SEED=123 inferram serve ...` makes requests reproducible; a
  request with an explicit `seed` overrides it.
- Manual: `GET /v1/defaults` returns the launch values; the web UI controls show
  them; `GET /` renders and a chat turn still works.

## Notes / deliberate non-goals

- Per-request `temperature`/`top_p`/`max_tokens` are *not* range-validated on
  the API (kept permissive like the sampler); only launch defaults are checked.
- `stop` remains per-request only.
- No web-UI control for `preserve_thinking` (the server default applies to UI
  traffic because the UI does not send that kwarg).