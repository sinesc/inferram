//! OpenAI-compatible HTTP server: hand-rolled HTTP/1.1 over `TcpListener`,
//! one thread per connection, `Connection: close` per request (the prototype
//! handles one request per connection; keep-alive is not implemented).
//!
//! All model work runs on a single worker thread - the model has one state
//! machine. Connection threads submit generation jobs over a channel and
//! receive per-token deltas back. Streaming responses are written by the
//! connection thread as deltas arrive; non-streaming responses are written
//! once the job completes. Generation therefore serialises in arrival order.
//!
//! Endpoints: `GET /health`, `GET /` (embedded web UI), `GET /v1/models`,
//! `POST /v1/chat/completions` (SSE + JSON), `POST /v1/completions`.
//! `tools` renders the tools block and the model's tool-call turns come back
//! as structured `tool_calls` with `finish_reason: "tool_calls"`; see
//! dev/plans/tool-call-support-plan.md. `finish_reason` is `stop`,
//! `tool_calls`, `length` or `error`, and a stream always
//! ends with a finish chunk plus `[DONE]` - also when the engine failed, so a
//! client can tell a truncation from a completed answer. `INFERRAM_STATS=1` logs
//! the backend counters after every request. `INFERRAM_TPS_INTERVAL=<s>` prints
//! per-phase progress (reading/thinking/writing/tool-call: tokens and rate) to
//! stderr every `<s>` seconds and once when a phase ends; unset/0 disables it.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::Arc;
use std::thread;

use serde_json::{json, Value};

use crate::backend::{Backend, BackendSession};
use crate::sampler::SplitMix64;
use crate::template::{self, ChatOpts, Message};
use crate::tokenizer::Tokenizer;
use crate::toolcall::{CallEvent, ParsedCall};

#[derive(Clone)]
pub struct ServerConfig {
    pub host: String,
    pub port: u16,
    pub model_name: String,
    pub ctx: usize,
    pub max_tokens_default: usize,
    /// session prefix cache (reused across requests); `--no-prefix-cache` turns it off
    pub prefix_cache: bool,
    // server-launch defaults; a request field overrides each of these
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub seed: u64,
    pub enable_thinking: Option<bool>,
    pub reasoning_effort: Option<String>,
    pub preserve_thinking: Option<bool>,
}

// ---- job plumbing ---------------------------------------------------------------------

#[derive(Clone)]
struct JobParams {
    stream: bool,
    temperature: f32,
    top_k: usize,
    top_p: f32,
    max_tokens: usize,
    stop: Vec<String>,
    seed: u64,
}

struct Job {
    prompt_ids: Vec<u32>,
    params: JobParams,
    /// per-request delta channel; the worker sends every decoded delta here
    out: Sender<Out>,
}

enum Out {
    /// one decoded step; at most one field is non-empty
    Delta { reasoning: String, content: String },
    /// a tool call began (its `<function=NAME>` header completed)
    ToolCallStart { index: usize, name: String },
    /// an argument fragment of the tool call at `index`
    ToolCallArgs { index: usize, fragment: String },
    Finished {
        text: String,
        reasoning: String,
        prompt_tokens: usize,
        completion_tokens: usize,
        /// OpenAI finish_reason: "stop" (stop token or stop string),
        /// "tool_calls" (at least one tool call completed), or "length"
        /// (max_tokens reached while the model still had more to say)
        finish: &'static str,
        tool_calls: Vec<ParsedCall>,
    },
    /// The engine stopped the job with an error (context exhausted, a device
    /// allocation failure, ...). Whatever was decoded before it is kept: an
    /// error mid-answer is not a reason to throw away half a reply, and the old
    /// behaviour of dropping the text plus the error message left clients with a
    /// silently truncated answer they could not explain.
    Failed {
        message: String,
        text: String,
        reasoning: String,
        prompt_tokens: usize,
        completion_tokens: usize,
        tool_calls: Vec<ParsedCall>,
    },
}

/// Drain incremental tool-call events from the answer stream onto the
/// per-request channel. `started` counts calls begun in this response and
/// gives each its `call_N` index.
fn drain_events(ans: &mut template::AnswerStream, out: &Sender<Out>, started: &mut usize) {
    for ev in ans.take_events() {
        match ev {
            CallEvent::Start { name } => {
                let _ = out.send(Out::ToolCallStart {
                    index: *started,
                    name,
                });
                *started += 1;
            }
            CallEvent::Args { fragment } => {
                let _ = out.send(Out::ToolCallArgs {
                    index: started.saturating_sub(1),
                    fragment,
                });
            }
        }
    }
}

fn stop_hit(text: &str, stop: &[String]) -> Option<usize> {
    for s in stop {
        if s.is_empty() {
            continue;
        }
        if let Some(pos) = text.find(s.as_str()) {
            return Some(pos);
        }
    }
    None
}

/// Largest byte index <= i that is a UTF-8 char boundary of `s`.
fn floor_char_boundary(s: &str, i: usize) -> usize {
    let mut i = i.min(s.len());
    while i > 0 && !s.is_char_boundary(i) {
        i -= 1;
    }
    i
}

// ---- progress status (INFERRAM_TPS_INTERVAL) ------------------------------------------------

/// `INFERRAM_TPS_INTERVAL`: status interval in seconds; 0/unset/invalid disables.
fn status_interval() -> Option<f64> {
    std::env::var("INFERRAM_TPS_INTERVAL")
        .ok()
        .and_then(|s| s.parse::<f64>().ok())
        .filter(|v| *v > 0.0)
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Phase {
    Reading,
    Thinking,
    Writing,
    ToolCall,
}

impl Phase {
    fn label(self) -> &'static str {
        match self {
            Phase::Reading => "reading",
            Phase::Thinking => "thinking",
            Phase::Writing => "writing",
            Phase::ToolCall => "tool-call",
        }
    }
}

fn format_status(phase: Phase, n: usize, total: usize, k: f64) -> String {
    format!(
        "{}: {}/{} tokens, {:.1} token/s",
        phase.label(),
        n,
        total,
        k
    )
}

/// Per-phase progress printer. All methods are no-ops while `interval` is
/// None, so a disabled server behaves exactly as before.
struct Progress {
    interval: Option<f64>, // None = disabled
    phase: Phase,
    n: usize,                  // tokens in the current phase
    total: usize,              // uncached prompt len (Reading) or max_tokens
    start: std::time::Instant, // current phase start
    last: std::time::Instant,  // last print (periodic + phase-finish)
    finalized: bool,           // current phase's finish line already printed
}

impl Progress {
    fn new(interval: Option<f64>, phase: Phase, total: usize) -> Self {
        let now = std::time::Instant::now();
        Self {
            interval,
            phase,
            n: 0,
            total,
            start: now,
            last: now,
            finalized: false,
        }
    }

    /// Periodic line, if the interval elapsed. Silent once the phase is
    /// finalized (e.g. after prefill, while the first decode step runs).
    fn tick(&mut self) {
        if self.interval.is_none() || self.finalized {
            return;
        }
        if self.last.elapsed().as_secs_f64() >= self.interval.unwrap() {
            self.print();
            self.last = std::time::Instant::now();
        }
    }

    /// Force the finish line for the current phase (phase finished / job
    /// finished). Idempotent per phase via `finalized`. A phase that produced
    /// no tokens (e.g. the tool-close tag flipping straight to "writing" at
    /// the end of a call) prints nothing.
    fn finish_phase(&mut self) {
        if self.interval.is_some() && !self.finalized {
            if self.n > 0 {
                self.print();
            }
            self.finalized = true;
        }
    }

    fn print(&self) {
        let el = self.start.elapsed().as_secs_f64().max(1e-6);
        let k = self.n as f64 / el;
        eprintln!("{}", format_status(self.phase, self.n, self.total, k));
    }

    /// Switch phase: prints the outgoing phase (its final line, unless it was
    /// already printed - the prefill finish sets `finalized`), resets
    /// counters/timers. `total` follows the new phase.
    fn enter(&mut self, phase: Phase, total: usize) {
        if self.interval.is_none() || phase == self.phase {
            return;
        }
        self.finish_phase();
        self.phase = phase;
        self.n = 0;
        self.total = total;
        let now = std::time::Instant::now();
        self.start = now;
        self.last = now;
        self.finalized = false;
    }
}

/// Phase of one generated token, evaluated after `AnswerStream::push`.
fn phase_of(ans: &template::AnswerStream) -> Phase {
    if ans.in_think() {
        Phase::Thinking
    } else if ans.in_tool() {
        Phase::ToolCall
    } else {
        Phase::Writing
    }
}

/// The generation loop, run on the worker thread. Pushes decoded deltas and a
/// final result over `out`.
///
/// Stopping: the sampler leaves control tokens samplable (a model stops by
/// sampling im_end), so the loop breaks as soon as a step lands on one of
/// `Tokenizer::stop_ids()` and never feeds it back.
///
/// Text handling lives in `template::AnswerStream`: prefix-stable UTF-8 (never
/// a cut character, never a re-sent block) plus the think-block split that puts
/// private reasoning in `reasoning_content` instead of the answer.
///
/// Stop strings clip the answer: the trailing `len(stop) - 1` bytes are held
/// back from the stream so a match is never split across two deltas, and the
/// matched string itself is never sent.
fn generate_job(model: &dyn Backend, sess: &mut dyn BackendSession, tok: &Tokenizer, job: &Job) {
    let out = &job.out;
    let p = &job.params;
    let stop_ids = tok.stop_ids();
    let mut rng = SplitMix64::new(p.seed);
    let ids: Vec<u32> = job.prompt_ids.clone();
    let prompt_tokens = ids.len();

    // The worker owns ONE session and serves every request with it. The
    // client re-sends the whole conversation each turn, so reuse the common
    // token prefix instead of resetting (which would re-prefill the entire
    // history on every turn). A non-matching conversation falls back to a
    // reset and a full prefill inside `reuse_prefix`.
    let reuse = match model.reuse_prefix(sess, &ids) {
        Ok(k) => k.min(ids.len().saturating_sub(1)),
        Err(e) => {
            sess.reset();
            let _ = out.send(Out::Failed {
                message: e.to_string(),
                text: String::new(),
                reasoning: String::new(),
                prompt_tokens,
                completion_tokens: 0,
                tool_calls: Vec::new(),
            });
            return;
        }
    };

    // thinking enabled -> the generation prompt ends inside a think block, so
    // everything up to the close tag is reasoning
    let start_in_think = tok
        .token_id(template::THINK_O)
        .is_some_and(|t| ids.last().copied() == Some(t));

    // Progress status (INFERRAM_TPS_INTERVAL). Chunked prefill only runs
    // when enabled, so the default path keeps its single forward call.
    let interval = status_interval();
    let mut prog = Progress::new(interval, Phase::Reading, ids.len() - reuse);
    let mut logits = if interval.is_some() {
        let mut last = Vec::new();
        for (i, part) in ids[reuse..].chunks(model.prefill_batch()).enumerate() {
            // periodic line between chunks (before forwarding the next one,
            // so the final chunk never double-prints with finish_phase)
            if i > 0 {
                prog.tick();
            }
            match model.forward(sess, part) {
                Ok(l) => last = l,
                Err(e) => {
                    sess.reset();
                    let _ = out.send(Out::Failed {
                        message: e.to_string(),
                        text: String::new(),
                        reasoning: String::new(),
                        prompt_tokens,
                        completion_tokens: 0,
                        tool_calls: Vec::new(),
                    });
                    return;
                }
            }
            prog.n += part.len();
        }
        // a failed read prints nothing; a finished one prints its final line
        prog.finish_phase();
        last
    } else {
        match model.forward(sess, &ids[reuse..]) {
            Ok(l) => l,
            Err(e) => {
                sess.reset();
                let _ = out.send(Out::Failed {
                    message: e.to_string(),
                    text: String::new(),
                    reasoning: String::new(),
                    prompt_tokens,
                    completion_tokens: 0,
                    tool_calls: Vec::new(),
                });
                return;
            }
        }
    };
    sess.save_prompt_checkpoint();

    let mut generated = 0usize;
    let mut ans = template::AnswerStream::new(tok, start_in_think);
    // completed tool calls, in emission order; also the source for the final
    // (non-streaming) response, so they are kept here AND sent as events
    let mut calls: Vec<ParsedCall> = Vec::new();
    // tool calls begun (not necessarily completed) this response, for the
    // streaming event index
    let mut started = 0usize;
    let mut text = String::new();
    let mut finish = "length";
    let mut clipped = false;
    // Bytes of answer text already released to the client. While stop strings
    // are in play the tail stays held back, so a stop sequence can never be
    // split across two deltas (and never reaches the client at all).
    let hold: usize = p
        .stop
        .iter()
        .map(|s| s.len().saturating_sub(1))
        .max()
        .unwrap_or(0);
    let mut sent = 0usize;
    let mut client_gone = false;

    macro_rules! handle_token {
        ($next:expr) => {{
            let next = $next;
            generated += 1;
            let (r_piece, _c_piece) = ans.push(next);
            prog.n += 1;
            prog.enter(phase_of(&ans), p.max_tokens);
            prog.tick();
            for call in ans.take_calls() {
                calls.push(call);
            }
            drain_events(&mut ans, out, &mut started);
            let full = ans.content().to_string();
            let hit = stop_hit(&full, &p.stop);
            let cut = match hit {
                Some(pos) => pos,
                None => floor_char_boundary(&full, full.len().saturating_sub(hold)),
            };
            if cut > sent || !r_piece.is_empty() {
                let piece = if cut > sent {
                    full[sent..cut].to_string()
                } else {
                    String::new()
                };
                sent = sent.max(cut);
                if out
                    .send(Out::Delta {
                        reasoning: r_piece,
                        content: piece,
                    })
                    .is_err()
                {
                    // the client disconnected: stop generating instead of
                    // draining the whole max_tokens budget in the background
                    client_gone = true;
                }
            }
            if client_gone {
                false
            } else if let Some(pos) = hit {
                // the stop string itself is not part of the answer
                text = full[..pos].to_string();
                sent = pos;
                finish = "stop";
                clipped = true;
                false
            } else {
                true
            }
        }};
    }

    if model.spec_drafts_max() > 0 {
        let pending_opt = crate::sampler::sample_step(
            &logits,
            p.temperature,
            p.top_k,
            p.top_p,
            &mut rng,
            &stop_ids,
        );
        if pending_opt.is_none() {
            finish = "stop";
        }
        if let Some(pending) = pending_opt {
            let cont = handle_token!(pending);
            if cont && generated < p.max_tokens {
                let mut pending_tok = pending;
                while generated < p.max_tokens {
                    let remain = p.max_tokens - generated;
                    let round = match crate::spec::spec_round(
                        model,
                        sess,
                        pending_tok,
                        model.spec_drafts_max(),
                        p.temperature,
                        p.top_k,
                        p.top_p,
                        &mut rng,
                        &stop_ids,
                        remain,
                        |t| handle_token!(t),
                    ) {
                        Ok(r) => r,
                        Err(e) => {
                            let _ = ans.finish();
                            drain_events(&mut ans, out, &mut started);
                            prog.finish_phase();
                            sess.reset();
                            let _ = out.send(Out::Failed {
                                message: e.to_string(),
                                text: ans.content().to_string(),
                                reasoning: ans.reasoning().to_string(),
                                prompt_tokens,
                                completion_tokens: generated,
                                tool_calls: calls,
                            });
                            return;
                        }
                    };
                    if round.stopped {
                        if round.stop_token {
                            finish = "stop";
                        }
                        break;
                    }
                    pending_tok = match round.next_pending {
                        Some(t) => t,
                        None => break,
                    };
                }
            }
        }
    } else {
        loop {
            if generated >= p.max_tokens {
                break;
            }
            let next = match crate::sampler::sample_step(
                &logits,
                p.temperature,
                p.top_k,
                p.top_p,
                &mut rng,
                &stop_ids,
            ) {
                Some(t) => t,
                // stop token (greedy argmax or sampled) or nothing samplable
                None => {
                    finish = "stop";
                    break;
                }
            };
            let cont = handle_token!(next);
            if !cont || generated >= p.max_tokens {
                break;
            }
            logits = match model.forward(sess, &[next]) {
                Ok(l) => l,
                Err(e) => {
                    // keep the partial answer: the error explains the cut-off.
                    // finish() flushes a half-emitted character into the stored
                    // text, so read the complete strings after it.
                    let _ = ans.finish();
                    drain_events(&mut ans, out, &mut started);
                    prog.finish_phase();
                    sess.reset();
                    let _ = out.send(Out::Failed {
                        message: e.to_string(),
                        text: ans.content().to_string(),
                        reasoning: ans.reasoning().to_string(),
                        prompt_tokens,
                        completion_tokens: generated,
                        // calls completed before the error are kept, like the
                        // partial text; one still open at the cut is gone
                        tool_calls: calls,
                    });
                    return;
                }
            };
        }
    }

    if client_gone {
        // aborted mid-stream: discard the partial turn state so the next
        // request starts from a clean session (and no queued work spins)
        sess.reset();
        return;
    }

    if !clipped {
        // release a character the length cut sliced in half, then the held tail
        let (r, _c) = ans.finish();
        drain_events(&mut ans, out, &mut started);
        let full = ans.content().to_string();
        let tail = if full.len() > sent {
            full[sent..].to_string()
        } else {
            String::new()
        };
        if !r.is_empty() || !tail.is_empty() {
            let _ = out.send(Out::Delta {
                reasoning: r,
                content: tail,
            });
        }
        text = full;
    }
    let reasoning = ans.reasoning().to_string();

    // a completed call is how the turn ended, whatever else also did
    if !calls.is_empty() {
        finish = "tool_calls";
    }

    prog.finish_phase();
    let _ = out.send(Out::Finished {
        text,
        reasoning,
        prompt_tokens,
        completion_tokens: generated,
        finish,
        tool_calls: calls,
    });
}

// ---- request parsing ----------------------------------------------------------------------

fn parse_stop(v: Option<&Value>) -> Vec<String> {
    match v {
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(a)) => a
            .iter()
            .filter_map(|x| x.as_str().map(String::from))
            .collect(),
        _ => Vec::new(),
    }
}

/// `tools`: an optional array of tool objects; absent/null/empty -> None.
fn parse_tools(body: &Value) -> Result<Option<Vec<Value>>, (u16, String)> {
    match body.get("tools") {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Array(a)) => {
            for t in a {
                if !t.is_object() {
                    return Err((400, "tools entries must be objects".into()));
                }
            }
            if a.is_empty() {
                Ok(None)
            } else {
                Ok(Some(a.clone()))
            }
        }
        Some(_) => Err((400, "tools must be an array".into())),
    }
}

/// `tool_choice`: absent/null/"auto" keeps the tools block, "none" drops it,
/// anything else is rejected (the engine has no constrained decoding to force
/// a call, so "required" and forced-function forms cannot be honoured).
fn tool_choice_drops_tools(body: &Value) -> Result<bool, (u16, String)> {
    match body.get("tool_choice") {
        None | Some(Value::Null) => Ok(false),
        Some(Value::String(s)) if s == "auto" => Ok(false),
        Some(Value::String(s)) if s == "none" => Ok(true),
        Some(_) => Err((400, "tool_choice must be \"auto\" or \"none\"".into())),
    }
}

/// `(enable_thinking, reasoning_effort, preserve_thinking)`.
type ThinkingOpts = (Option<bool>, Option<String>, Option<bool>);

/// Resolve the thinking options for a chat request: `chat_template_kwargs` win,
/// the server defaults fill the gaps. The (enable_thinking, effort) pair is
/// validated by the template, so a conflict becomes a 400 downstream.
fn resolve_thinking(body: &Value, cfg: &ServerConfig) -> Result<ThinkingOpts, (u16, String)> {
    let kws = body.get("chat_template_kwargs");
    let kw = |key: &str| -> Option<Value> {
        kws.and_then(|k| k.get(key))
            .filter(|v| !v.is_null())
            .cloned()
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

/// One OpenAI `tool_calls` entry. `arguments` is the string-JSON contract;
/// `py_json` renders it byte-identically to how the template re-renders the
/// call when the client echoes it back.
fn tool_call_json(index: usize, call: &ParsedCall) -> Value {
    json!({
        "index": index,
        "id": format!("call_{}", index),
        "type": "function",
        "function": {
            "name": call.name,
            "arguments": template::py_json(&call.arguments),
        }
    })
}

/// The first delta chunk of one streamed tool call: id, type and name.
fn tool_start_json(index: usize, name: &str) -> Value {
    json!({
        "index": index,
        "id": format!("call_{}", index),
        "type": "function",
        "function": {
            "name": name,
            "arguments": "",
        }
    })
}

/// A follow-up delta chunk appending an argument fragment to call `index`.
fn tool_args_json(index: usize, fragment: &str) -> Value {
    json!({
        "index": index,
        "function": { "arguments": fragment }
    })
}

/// The `message.tool_calls` array for a final response.
fn tool_calls_json(calls: &[ParsedCall]) -> Value {
    Value::Array(
        calls
            .iter()
            .enumerate()
            .map(|(i, c)| tool_call_json(i, c))
            .collect(),
    )
}

fn num_field(body: &Value, key: &str, default: f64) -> Result<f64, (u16, String)> {
    match body.get(key) {
        Some(v) if !v.is_null() => v
            .as_f64()
            .ok_or_else(|| (400, format!("{} must be a number", key))),
        _ => Ok(default),
    }
}

fn int_field(body: &Value, key: &str, default: u64) -> Result<u64, (u16, String)> {
    match body.get(key) {
        Some(v) if !v.is_null() => v
            .as_u64()
            .ok_or_else(|| (400, format!("{} must be an integer", key))),
        _ => Ok(default),
    }
}

fn max_tokens_field(body: &Value, cfg: &ServerConfig) -> Result<usize, (u16, String)> {
    let key = if body.get("max_tokens").is_some() {
        "max_tokens"
    } else {
        "max_completion_tokens"
    };
    match body.get(key) {
        Some(v) if !v.is_null() => int_field(body, key, 0).map(|n| n as usize),
        _ => Ok(cfg.max_tokens_default),
    }
}

/// Completion budget for a request: what was asked for (0 or absent means the
/// server default), clamped to the room the context window actually has left.
/// Without the clamp a `max_tokens` at or above `--ctx` walked the session past
/// the end of the cache and the request died on a backend error instead of
/// ending the way a full budget should: `finish_reason: "length"`.
fn clamp_max_tokens(requested: usize, prompt_len: usize, cfg: &ServerConfig) -> usize {
    let want = if requested == 0 {
        cfg.max_tokens_default
    } else {
        requested
    };
    // the caller rejects a prompt that leaves no room, so `room >= 1`
    let room = cfg.ctx.saturating_sub(prompt_len).max(1);
    want.min(room)
}

fn job_params(body: &Value, cfg: &ServerConfig) -> Result<JobParams, (u16, String)> {
    Ok(JobParams {
        stream: body
            .get("stream")
            .and_then(|s| s.as_bool())
            .unwrap_or(false),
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

// ---- HTTP plumbing --------------------------------------------------------------------------

struct Request {
    method: String,
    path: String,
    body: Vec<u8>,
}

fn read_request(stream: &TcpStream) -> std::io::Result<Option<Request>> {
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut request_line = String::new();
    if reader.read_line(&mut request_line)? == 0 {
        return Ok(None); // closed before any bytes
    }
    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let path = parts.next().unwrap_or("/").to_string();

    let mut content_length = 0usize;
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line)? == 0 {
            break;
        }
        let trimmed = line.trim_end();
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            if k.eq_ignore_ascii_case("content-length") {
                content_length = v.trim().parse().unwrap_or(0);
            }
        }
    }
    let mut body = vec![0u8; content_length];
    if content_length > 0 {
        reader.read_exact(&mut body)?;
    }
    Ok(Some(Request { method, path, body }))
}

fn status_text(status: u16) -> &'static str {
    match status {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        405 => "Method Not Allowed",
        500 => "Internal Server Error",
        501 => "Not Implemented",
        _ => "OK",
    }
}

fn error_body(msg: &str) -> Value {
    json!({"error": {"message": msg, "type": "invalid_request_error"}})
}

fn respond(stream: &mut TcpStream, status: u16, ctype: &str, body: &[u8]) -> std::io::Result<()> {
    let head = format!(
        "HTTP/1.1 {} {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        status,
        status_text(status),
        ctype,
        body.len()
    );
    stream.write_all(head.as_bytes())?;
    stream.write_all(body)?;
    stream.flush()
}

fn respond_json(stream: &mut TcpStream, status: u16, value: &Value) -> std::io::Result<()> {
    let body = value.to_string();
    respond(stream, status, "application/json", body.as_bytes())
}

/// One SSE frame.
fn sse(stream: &mut TcpStream, value: &Value) -> std::io::Result<()> {
    stream.write_all(format!("data: {}\n\n", value).as_bytes())?;
    stream.flush()
}

/// The terminating chunk of a stream: an explicit `finish_reason` plus usage.
/// `finish` is "stop", "length" or "error" (the engine gave up mid-turn).
fn final_chunk_json(created: i64, model: &str, finish: &str, pt: usize, ct: usize) -> Value {
    json!({
        "id": format!("chatcmpl-{}", created),
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "delta": {}, "finish_reason": finish}],
        "usage": {
            "prompt_tokens": pt,
            "completion_tokens": ct,
            "total_tokens": pt + ct,
        }
    })
}

/// Close a stream the way a normal turn closes: finish chunk, then the `[DONE]`
/// sentinel. Sent on every exit path, success or failure, so a client can always
/// tell "the engine said stop" from "the connection went away".
fn finish_stream(
    stream: &mut TcpStream,
    created: i64,
    model: &str,
    finish: &str,
    pt: usize,
    ct: usize,
) -> std::io::Result<()> {
    let r = sse(stream, &final_chunk_json(created, model, finish, pt, ct));
    let _ = stream.write_all(b"data: [DONE]\n\n");
    let _ = stream.flush();
    r
}

// ---- connection handling ------------------------------------------------------------------------

const WEB_UI: &str = include_str!("../webui/index.html");

fn serve_connection(
    mut stream: TcpStream,
    jobs: Sender<Job>,
    cfg: &ServerConfig,
    tok: &Arc<Tokenizer>,
) -> std::io::Result<()> {
    let _ = stream.set_nodelay(true);
    let req = match read_request(&stream)? {
        Some(r) => r,
        None => return Ok(()),
    };

    // static routes
    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/health") => {
            return respond(&mut stream, 200, "application/json", b"{\"status\":\"ok\"}");
        }
        ("GET", "/") => {
            return respond(
                &mut stream,
                200,
                "text/html; charset=utf-8",
                WEB_UI.as_bytes(),
            );
        }
        ("GET", "/v1/models") => {
            let body = json!({
                "object": "list",
                "data": [{
                    "id": cfg.model_name,
                    "object": "model",
                    "created": 0,
                    "owned_by": "inferram",
                }]
            });
            return respond_json(&mut stream, 200, &body);
        }
        ("GET", "/v1/defaults") => {
            // effective launch defaults; the web UI seeds its controls from this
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
        ("POST", "/v1/chat/completions") | ("POST", "/v1/completions") => {}
        ("GET", _) => {
            let body = error_body("not found");
            return respond_json(&mut stream, 404, &body);
        }
        _ => {
            let body = error_body("method not allowed");
            return respond_json(&mut stream, 405, &body);
        }
    }

    let is_chat = req.path == "/v1/chat/completions";
    let body: Value = match serde_json::from_slice(&req.body) {
        Ok(v) => v,
        Err(e) => {
            let body = error_body(&format!("invalid JSON: {}", e));
            return respond_json(&mut stream, 400, &body);
        }
    };

    // tools: render the tools block; tool_choice "none" suppresses it
    let mut tools: Option<Vec<Value>> = None;
    if is_chat {
        match parse_tools(&body) {
            Ok(t) => tools = t,
            Err((code, msg)) => {
                let body = error_body(&msg);
                return respond_json(&mut stream, code, &body);
            }
        }
        match tool_choice_drops_tools(&body) {
            Ok(true) => tools = None,
            Ok(false) => {}
            Err((code, msg)) => {
                let body = error_body(&msg);
                return respond_json(&mut stream, code, &body);
            }
        }
    }

    let mut params = match job_params(&body, cfg) {
        Ok(p) => p,
        Err((code, msg)) => {
            let body = error_body(&msg);
            return respond_json(&mut stream, code, &body);
        }
    };

    // prompt ids
    let prompt_ids: Vec<u32> = if is_chat {
        let messages_v = match body.get("messages").and_then(|m| m.as_array()) {
            Some(a) => a,
            None => {
                let body = error_body("messages must be an array");
                return respond_json(&mut stream, 400, &body);
            }
        };
        let mut messages = Vec::new();
        for m in messages_v {
            match Message::from_value(m) {
                Ok(msg) => messages.push(msg),
                Err(e) => {
                    let body = error_body(&format!("message: {}", e));
                    return respond_json(&mut stream, 400, &body);
                }
            }
        }
        let (enable_thinking, reasoning_effort, preserve_thinking) =
            match resolve_thinking(&body, cfg) {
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
        let segs = match template::build_segments(&messages, tools.as_deref(), &opts) {
            Ok(s) => s,
            Err(e) => {
                let body = error_body(&format!("template: {}", e));
                return respond_json(&mut stream, 400, &body);
            }
        };
        match template::to_tokens(&segs, tok) {
            Ok(ids) => ids,
            Err(e) => {
                let body = error_body(&format!("encode: {}", e));
                return respond_json(&mut stream, 400, &body);
            }
        }
    } else {
        match body.get("prompt") {
            Some(Value::String(text)) => match tok.encode(text, false) {
                Ok(ids) => ids,
                Err(e) => {
                    let body = error_body(&format!("encode: {}", e));
                    return respond_json(&mut stream, 400, &body);
                }
            },
            Some(Value::Array(a)) => match a
                .iter()
                .map(|x| x.as_u64().map(|t| t as u32))
                .collect::<Option<Vec<u32>>>()
            {
                Some(ids) => ids,
                None => {
                    let body = error_body("prompt array entries must be integer token ids");
                    return respond_json(&mut stream, 400, &body);
                }
            },
            _ => {
                let body = error_body("prompt must be a string or an array of token ids");
                return respond_json(&mut stream, 400, &body);
            }
        }
    };

    if prompt_ids.is_empty() {
        let body = error_body("empty prompt");
        return respond_json(&mut stream, 400, &body);
    }
    if prompt_ids.len() + 1 > cfg.ctx {
        let body = error_body(&format!(
            "prompt of {} tokens exceeds the context limit ({})",
            prompt_ids.len(),
            cfg.ctx
        ));
        return respond_json(&mut stream, 400, &body);
    }
    // the window decides how much of the requested budget is real
    params.max_tokens = clamp_max_tokens(params.max_tokens, prompt_ids.len(), cfg);

    let created = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0) as i64;

    // submit the job; the worker pushes deltas onto this channel
    let (out_tx, out_rx): (Sender<Out>, Receiver<Out>) = mpsc::channel();
    let job = Job {
        prompt_ids,
        params: params.clone(),
        out: out_tx,
    };
    if jobs.send(job).is_err() {
        let body = error_body("server is shutting down");
        return respond_json(&mut stream, 500, &body);
    }

    if params.stream {
        let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
        stream.write_all(head.as_bytes())?;
        stream.flush()?;

        let role_chunk = json!({
            "id": format!("chatcmpl-{}", created),
            "object": "chat.completion.chunk",
            "created": created,
            "model": cfg.model_name,
            "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": null}]
        });
        stream.write_all(format!("data: {}\n\n", role_chunk).as_bytes())?;
        stream.flush()?;

        let mut deltas = 0usize;
        loop {
            match out_rx.recv() {
                Ok(Out::Delta { reasoning, content }) => {
                    if reasoning.is_empty() && content.is_empty() {
                        continue;
                    }
                    deltas += 1;
                    // empty fields are omitted, so clients never see a null
                    // content alongside a reasoning-only chunk
                    let mut delta = serde_json::Map::new();
                    if !content.is_empty() {
                        delta.insert("content".into(), json!(content));
                    }
                    if !reasoning.is_empty() {
                        delta.insert("reasoning_content".into(), json!(reasoning));
                    }
                    let chunk = json!({
                        "id": format!("chatcmpl-{}", created),
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": cfg.model_name,
                        "choices": [{"index": 0, "delta": delta, "finish_reason": null}]
                    });
                    stream.write_all(format!("data: {}\n\n", chunk).as_bytes())?;
                    stream.flush()?;
                }
                Ok(Out::ToolCallStart { index, name }) => {
                    // first chunk of a call: id/type/name, empty arguments;
                    // the fragments arrive as ToolCallArgs chunks
                    let chunk = json!({
                        "id": format!("chatcmpl-{}", created),
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": cfg.model_name,
                        "choices": [{
                            "index": 0,
                            "delta": {"tool_calls": [tool_start_json(index, &name)]},
                            "finish_reason": null
                        }]
                    });
                    stream.write_all(format!("data: {}\n\n", chunk).as_bytes())?;
                    stream.flush()?;
                }
                Ok(Out::ToolCallArgs { index, fragment }) => {
                    let chunk = json!({
                        "id": format!("chatcmpl-{}", created),
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": cfg.model_name,
                        "choices": [{
                            "index": 0,
                            "delta": {"tool_calls": [tool_args_json(index, &fragment)]},
                            "finish_reason": null
                        }]
                    });
                    stream.write_all(format!("data: {}\n\n", chunk).as_bytes())?;
                    stream.flush()?;
                }
                Ok(Out::Finished {
                    text: _,
                    reasoning: _,
                    prompt_tokens,
                    completion_tokens: ct,
                    finish,
                    tool_calls: _,
                }) => {
                    return finish_stream(
                        &mut stream,
                        created,
                        &cfg.model_name,
                        finish,
                        prompt_tokens,
                        ct,
                    );
                }
                Ok(Out::Failed {
                    message,
                    prompt_tokens,
                    completion_tokens,
                    ..
                }) => {
                    // Name the failure, then close the stream normally. Writing
                    // only an error frame (the old behaviour) left clients that
                    // read `choices[].delta` staring at a mid-sentence answer
                    // with no finish_reason and no [DONE].
                    let _ = sse(
                        &mut stream,
                        &json!({"error": {"message": message, "type": "server_error",
                                           "code": "generation_failed"}}),
                    );
                    return finish_stream(
                        &mut stream,
                        created,
                        &cfg.model_name,
                        "error",
                        prompt_tokens,
                        completion_tokens,
                    );
                }
                Err(_) => {
                    // the worker died or the job was dropped without a result:
                    // say so rather than ending the stream quietly
                    let _ = sse(
                        &mut stream,
                        &json!({"error": {"message": "generation produced no result (worker stopped)",
                                           "type": "server_error",
                                           "code": "worker_stopped"}}),
                    );
                    return finish_stream(
                        &mut stream,
                        created,
                        &cfg.model_name,
                        "error",
                        0,
                        deltas,
                    );
                }
            }
        }
    } else {
        loop {
            match out_rx.recv() {
                Ok(Out::Delta { .. })
                | Ok(Out::ToolCallStart { .. })
                | Ok(Out::ToolCallArgs { .. }) => continue,
                Ok(Out::Finished {
                    text,
                    reasoning,
                    prompt_tokens,
                    completion_tokens,
                    finish,
                    tool_calls,
                }) => {
                    let mut message = json!({"role": "assistant", "content": text});
                    if !reasoning.is_empty() {
                        message
                            .as_object_mut()
                            .unwrap()
                            .insert("reasoning_content".into(), json!(reasoning));
                    }
                    if !tool_calls.is_empty() {
                        let m = message.as_object_mut().unwrap();
                        m.insert("tool_calls".into(), tool_calls_json(&tool_calls));
                        // OpenAI sends null content when the turn is only a call
                        if text.is_empty() {
                            m.insert("content".into(), Value::Null);
                        }
                    }
                    let resp = json!({
                        "id": format!("chatcmpl-{}", created),
                        "object": "chat.completion",
                        "created": created,
                        "model": cfg.model_name,
                        "choices": [{
                            "index": 0,
                            "message": message,
                            "finish_reason": finish,
                        }],
                        "usage": {
                            "prompt_tokens": prompt_tokens,
                            "completion_tokens": completion_tokens,
                            "total_tokens": prompt_tokens + completion_tokens,
                        }
                    });
                    return respond_json(&mut stream, 200, &resp);
                }
                Ok(Out::Failed {
                    message,
                    text,
                    reasoning,
                    prompt_tokens,
                    completion_tokens,
                    tool_calls,
                }) => {
                    // Same contract as the stream: report the failure, keep the
                    // answer that was produced. finish_reason "error" says the
                    // turn was cut short by the engine, not by the model.
                    let mut msg = json!({"role": "assistant", "content": text});
                    if !reasoning.is_empty() {
                        msg.as_object_mut()
                            .unwrap()
                            .insert("reasoning_content".into(), json!(reasoning));
                    }
                    if !tool_calls.is_empty() {
                        let m = msg.as_object_mut().unwrap();
                        m.insert("tool_calls".into(), tool_calls_json(&tool_calls));
                        if text.is_empty() {
                            m.insert("content".into(), Value::Null);
                        }
                    }
                    let resp = json!({
                        "id": format!("chatcmpl-{}", created),
                        "object": "chat.completion",
                        "created": created,
                        "model": cfg.model_name,
                        "error": {"message": message, "type": "server_error",
                                  "code": "generation_failed"},
                        "choices": [{
                            "index": 0,
                            "message": msg,
                            "finish_reason": "error",
                        }],
                        "usage": {
                            "prompt_tokens": prompt_tokens,
                            "completion_tokens": completion_tokens,
                            "total_tokens": prompt_tokens + completion_tokens,
                        }
                    });
                    return respond_json(&mut stream, 200, &resp);
                }
                Err(_) => {
                    let body = error_body("generation produced no result (worker stopped)");
                    return respond_json(&mut stream, 500, &body);
                }
            }
        }
    }
}

// ---- entry point ---------------------------------------------------------------------------------

pub fn run(cfg: ServerConfig, model: Box<dyn Backend>, tok: Tokenizer) -> std::io::Result<()> {
    let tok = Arc::new(tok);
    let listener = TcpListener::bind((cfg.host.as_str(), cfg.port))?;
    eprintln!(
        "inferram server listening on http://{}:{}/ (model {})",
        cfg.host, cfg.port, cfg.model_name
    );

    let (job_tx, job_rx): (Sender<Job>, Receiver<Job>) = mpsc::channel();

    // worker: owns the model + session, runs generation jobs serially
    let tok_worker = tok.clone();
    let stats = std::env::var("INFERRAM_STATS").ok().as_deref() == Some("1");
    thread::spawn(move || {
        let mut sess = match model.new_session(cfg.ctx) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("FATAL: session alloc: {}", e);
                return;
            }
        };
        if cfg.prefix_cache {
            sess.enable_prefix_cache();
        }
        while let Ok(job) = job_rx.recv() {
            // A panicking job must not take the worker down with it: if it did,
            // the connection thread would see its delta channel close with no
            // result at all and every later request would be served by a dead
            // thread. `generate_job` reports engine errors itself; this catches
            // the bugs it cannot.
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                generate_job(&*model, sess.as_mut(), &tok_worker, &job)
            }));
            if let Err(p) = r {
                let msg = if let Some(s) = p.downcast_ref::<&str>() {
                    (*s).to_string()
                } else if let Some(s) = p.downcast_ref::<String>() {
                    s.clone()
                } else {
                    "unknown panic".to_string()
                };
                let _ = job.out.send(Out::Failed {
                    message: format!("worker panic: {}", msg),
                    text: String::new(),
                    reasoning: String::new(),
                    prompt_tokens: job.prompt_ids.len(),
                    completion_tokens: 0,
                    tool_calls: Vec::new(),
                });
                // the session may have been left mid-turn
                sess.reset();
            }
            // per-request counters: the VRAM/cache numbers are what tell a
            // truncated answer (cache pressure, context exhausted) apart from a
            // model that stopped on its own
            if stats {
                if let Some(lines) = model.stats_lines() {
                    eprintln!("stats: after {} prompt tokens", job.prompt_ids.len());
                    for l in lines {
                        eprintln!("stats: {l}");
                    }
                }
                if let Some(line) = sess.prefix_stats() {
                    eprintln!("stats: {line}");
                }
            }
            if let Err(e) = model.persist() {
                eprintln!("nvidia: could not save expert profile: {e}");
            }
        }
    });

    for stream in listener.incoming() {
        match stream {
            Ok(s) => {
                let job_tx = job_tx.clone();
                let cfg = cfg.clone();
                let tok = tok.clone();
                thread::spawn(move || {
                    if let Err(e) = serve_connection(s, job_tx, &cfg, &tok) {
                        eprintln!("connection error: {}", e);
                    }
                });
            }
            Err(e) => eprintln!("accept error: {}", e),
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stop_hit_finds_the_first_match_of_any_string() {
        let stop = vec!["zz".to_string(), "ab".to_string()];
        assert_eq!(stop_hit("xxaby", &stop), Some(2));
        assert_eq!(stop_hit("", &stop), None);
        // an empty stop entry never matches
        assert_eq!(stop_hit("abc", &["".to_string()]), None);
    }

    #[test]
    fn char_floor_never_splits_a_character() {
        let s = "caf\u{00E9} \u{1F44B}x"; // 'é' is 2 bytes, the wave 4
        for i in 0..=s.len() {
            let f = floor_char_boundary(s, i);
            assert!(s.is_char_boundary(f), "floor({}) = {}", i, f);
            assert!(f <= i);
        }
        assert_eq!(floor_char_boundary(s, s.len()), s.len());
        // cutting inside the emoji floors back to before it
        let wave = s.find('\u{1F44B}').unwrap();
        assert_eq!(floor_char_boundary(s, wave + 2), wave);
    }

    #[test]
    fn held_tail_keeps_a_split_stop_string_out_of_the_stream() {
        // the emission rule from generate_job: release everything except the
        // last len(stop)-1 bytes until a match completes
        let stop = vec!["STOP".to_string()];
        let hold = stop
            .iter()
            .map(|x| x.len().saturating_sub(1))
            .max()
            .unwrap();
        let mut sent = 0usize;
        let mut released = String::new();
        for chunk in ["go ", "now ST", "OP never", " again"] {
            let full = format!("{}{}", released, chunk);
            released = full;
            let hit = stop_hit(&released, &stop);
            let cut = match hit {
                Some(pos) => pos,
                None => floor_char_boundary(&released, released.len().saturating_sub(hold)),
            };
            if cut > sent {
                sent = cut;
            }
            if hit.is_some() {
                break;
            }
        }
        // neither the stop string nor a fragment of it ever went out
        assert_eq!(&released[..sent], "go now ");
        assert_eq!(sent, stop_hit(&released, &stop).unwrap());
    }

    fn cfg(ctx: usize) -> ServerConfig {
        ServerConfig {
            host: "127.0.0.1".into(),
            port: 0,
            model_name: "test".into(),
            ctx,
            max_tokens_default: 256,
            prefix_cache: true,
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            seed: 0,
            enable_thinking: None,
            reasoning_effort: None,
            preserve_thinking: None,
        }
    }

    #[test]
    fn max_tokens_is_clamped_to_the_context_window() {
        let c = cfg(16384);
        // a request for the whole window against a 30-token prompt cannot fit
        assert_eq!(clamp_max_tokens(16384, 30, &c), 16384 - 30);
        // smaller requests pass through untouched
        assert_eq!(clamp_max_tokens(200, 30, &c), 200);
        // 0 / absent falls back to the server default, then gets clamped
        assert_eq!(clamp_max_tokens(0, 30, &c), 256);
        assert_eq!(clamp_max_tokens(0, 16384 - 100, &c), 100);
        // never zero: a request must be able to produce at least one token
        assert_eq!(clamp_max_tokens(5000, 16383, &c), 1);
    }

    #[test]
    fn final_chunk_reports_finish_reason_and_usage() {
        let v = final_chunk_json(7, "m", "error", 1200, 274);
        assert_eq!(v["choices"][0]["finish_reason"], json!("error"));
        assert_eq!(v["choices"][0]["delta"], json!({}));
        assert_eq!(v["model"], json!("m"));
        assert_eq!(v["usage"]["prompt_tokens"], json!(1200));
        assert_eq!(v["usage"]["completion_tokens"], json!(274));
        assert_eq!(v["usage"]["total_tokens"], json!(1474));
        // an error is a terminal reason like any other, so a client that only
        // watches finish_reason still sees the turn end
        assert_eq!(
            final_chunk_json(1, "m", "stop", 1, 1)["choices"][0]["finish_reason"],
            json!("stop")
        );
    }

    #[test]
    fn tools_and_tool_choice_parsing() {
        // tools: absent / null / empty -> None; objects -> Some; else 400
        assert_eq!(parse_tools(&json!({})), Ok(None));
        assert_eq!(parse_tools(&json!({"tools": null})), Ok(None));
        assert_eq!(parse_tools(&json!({"tools": []})), Ok(None));
        let tools = json!([{"type": "function", "function": {"name": "f"}}]);
        assert_eq!(
            parse_tools(&json!({"tools": tools})),
            Ok(Some(vec![tools[0].clone()]))
        );
        assert!(parse_tools(&json!({"tools": "x"})).is_err());
        assert!(parse_tools(&json!({"tools": ["x"]})).is_err());

        // tool_choice: auto/absent keeps the block, none drops it, rest 400
        assert_eq!(tool_choice_drops_tools(&json!({})), Ok(false));
        assert_eq!(
            tool_choice_drops_tools(&json!({"tool_choice": null})),
            Ok(false)
        );
        assert_eq!(
            tool_choice_drops_tools(&json!({"tool_choice": "auto"})),
            Ok(false)
        );
        assert_eq!(
            tool_choice_drops_tools(&json!({"tool_choice": "none"})),
            Ok(true)
        );
        assert!(tool_choice_drops_tools(&json!({"tool_choice": "required"})).is_err());
        assert!(tool_choice_drops_tools(&json!({"tool_choice": {"type": "function"}})).is_err());
    }

    #[test]
    fn tool_call_json_shape() {
        let call = ParsedCall {
            name: "get_weather".into(),
            arguments: json!({"city": "Paris", "days": 3}),
        };
        let v = tool_call_json(1, &call);
        assert_eq!(v["index"], json!(1));
        assert_eq!(v["id"], json!("call_1"));
        assert_eq!(v["type"], json!("function"));
        assert_eq!(v["function"]["name"], json!("get_weather"));
        // arguments are string-JSON in the template's py_json layout, which is
        // byte-identical to what the template re-renders on echo-back
        assert_eq!(
            v["function"]["arguments"],
            json!("{\"city\": \"Paris\", \"days\": 3}")
        );
    }

    #[test]
    fn tool_start_json_shape() {
        let v = tool_start_json(2, "search");
        assert_eq!(v["index"], json!(2));
        assert_eq!(v["id"], json!("call_2"));
        assert_eq!(v["type"], json!("function"));
        assert_eq!(v["function"]["name"], json!("search"));
        assert_eq!(v["function"]["arguments"], json!(""));
    }

    #[test]
    fn tool_args_json_shape() {
        let v = tool_args_json(2, "{\"q\": \"paris");
        assert_eq!(v["index"], json!(2));
        assert_eq!(v["function"]["arguments"], json!("{\"q\": \"paris"));
        // follow-up chunks carry no id/type/name (clients merge by index)
        assert!(v.get("id").is_none());
        assert!(v["function"].get("name").is_none());
    }

    fn defaults_cfg() -> ServerConfig {
        ServerConfig {
            host: "127.0.0.1".into(),
            port: 0,
            model_name: "test".into(),
            ctx: 16384,
            max_tokens_default: 256,
            prefix_cache: true,
            temperature: 0.8,
            top_k: 40,
            top_p: 0.95,
            seed: 7,
            enable_thinking: None,
            reasoning_effort: None,
            preserve_thinking: None,
        }
    }

    #[test]
    fn job_params_use_server_defaults_when_request_omits_them() {
        let c = defaults_cfg();
        let p = job_params(&json!({}), &c).unwrap();
        assert_eq!(p.temperature, 0.8);
        assert_eq!(p.top_k, 40);
        assert_eq!(p.top_p, 0.95);
        assert_eq!(p.seed, 7);
        assert_eq!(p.max_tokens, 256);
    }

    #[test]
    fn job_params_request_overrides_server_defaults() {
        let c = defaults_cfg();
        let p = job_params(
            &json!({"temperature": 0.2, "top_k": 5, "top_p": 0.5, "seed": 3, "max_tokens": 64}),
            &c,
        )
        .unwrap();
        assert_eq!(p.temperature, 0.2);
        assert_eq!(p.top_k, 5);
        assert_eq!(p.top_p, 0.5);
        assert_eq!(p.seed, 3);
        assert_eq!(p.max_tokens, 64);
    }

    #[test]
    fn resolve_thinking_merges_request_over_server_defaults() {
        let mut c = defaults_cfg();
        c.enable_thinking = Some(false);
        c.reasoning_effort = Some("low".into());
        c.preserve_thinking = Some(true);
        // request omits everything -> server defaults
        assert_eq!(
            resolve_thinking(&json!({}), &c).unwrap(),
            (Some(false), Some("low".to_string()), Some(true))
        );
        // request overrides enable_thinking + preserve_thinking, effort stays
        let (et, re, pt) = resolve_thinking(
            &json!({"chat_template_kwargs": {"enable_thinking": true, "preserve_thinking": false}}),
            &c,
        )
        .unwrap();
        assert_eq!(et, Some(true));
        assert_eq!(re, Some("low".to_string()));
        assert_eq!(pt, Some(false));
        // wrong type -> 400
        assert!(resolve_thinking(
            &json!({"chat_template_kwargs": {"enable_thinking": "yes"}}),
            &c
        )
        .is_err());
    }

    #[test]
    fn phase_labels_and_status_format() {
        assert_eq!(Phase::Reading.label(), "reading");
        assert_eq!(Phase::Thinking.label(), "thinking");
        assert_eq!(Phase::Writing.label(), "writing");
        assert_eq!(Phase::ToolCall.label(), "tool-call");
        assert_eq!(
            format_status(Phase::Reading, 123, 456, 78.94),
            "reading: 123/456 tokens, 78.9 token/s"
        );
        assert_eq!(
            format_status(Phase::ToolCall, 0, 512, 0.0),
            "tool-call: 0/512 tokens, 0.0 token/s"
        );
    }

    #[test]
    fn progress_disabled_is_a_silent_noop() {
        // disabled: enter() must not switch phase (no printing machinery to
        // observe, but the state stays put and nothing panics)
        let mut p = Progress::new(None, Phase::Reading, 10);
        p.n += 3;
        p.tick();
        p.enter(Phase::Writing, 100);
        assert_eq!(p.phase, Phase::Reading);
        assert_eq!(p.n, 3);
        p.finish_phase();
        assert!(!p.finalized);
        // enabled: finish_phase is idempotent per phase and enter() moves on
        let mut p = Progress::new(Some(0.2), Phase::Reading, 10);
        p.n += 10;
        p.finish_phase();
        assert!(p.finalized);
        p.finish_phase(); // no second line
        p.enter(Phase::Writing, 100);
        assert_eq!(p.phase, Phase::Writing);
        assert_eq!(p.n, 0);
        assert_eq!(p.total, 100);
        assert!(!p.finalized);
    }
}
