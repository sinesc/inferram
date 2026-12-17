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
//! `tools` is recognised but returns 501 until the request path grows a test
//! for it. `finish_reason` is `stop`, `length` or `error`, and a stream always
//! ends with a finish chunk plus `[DONE]` - also when the engine failed, so a
//! client can tell a truncation from a completed answer. `INFERRAM_STATS=1` logs
//! the backend counters after every request.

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

#[derive(Clone)]
pub struct ServerConfig {
    pub host: String,
    pub port: u16,
    pub model_name: String,
    pub ctx: usize,
    pub max_tokens_default: usize,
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
    Finished {
        text: String,
        reasoning: String,
        prompt_tokens: usize,
        completion_tokens: usize,
        /// OpenAI finish_reason: "stop" (stop token or stop string) or
        /// "length" (max_tokens reached while the model still had more to say)
        finish: &'static str,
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
    },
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

    // The worker owns ONE session and serves every request with it. Resetting
    // here is what makes requests independent: the client re-sends the whole
    // conversation each turn, so without a reset the new prompt would be
    // appended after the previous turn's tokens and the model would literally
    // see the same message twice plus stale KV/SSM state in front of it.
    sess.reset();

    // thinking enabled -> the generation prompt ends inside a think block, so
    // everything up to the close tag is reasoning
    let start_in_think = tok
        .token_id(template::THINK_O)
        .is_some_and(|t| ids.last().copied() == Some(t));

    let mut logits = match model.forward(sess, &ids) {
        Ok(l) => l,
        Err(e) => {
            let _ = out.send(Out::Failed {
                message: e.to_string(),
                text: String::new(),
                reasoning: String::new(),
                prompt_tokens,
                completion_tokens: 0,
            });
            return;
        }
    };

    let mut generated = 0usize;
    let mut ans = template::AnswerStream::new(tok, start_in_think);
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
        generated += 1;

        let (r_piece, _c_piece) = ans.push(next);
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
            let _ = out.send(Out::Delta {
                reasoning: r_piece,
                content: piece,
            });
        }
        if let Some(pos) = hit {
            // the stop string itself is not part of the answer
            text = full[..pos].to_string();
            sent = pos;
            finish = "stop";
            clipped = true;
            break;
        }
        if generated >= p.max_tokens {
            break;
        }
        logits = match model.forward(sess, &[next]) {
            Ok(l) => l,
            Err(e) => {
                // keep the partial answer: the error explains the cut-off.
                // finish() flushes a half-emitted character into the stored
                // text, so read the complete strings after it.
                let _ = ans.finish();
                let _ = out.send(Out::Failed {
                    message: e.to_string(),
                    text: ans.content().to_string(),
                    reasoning: ans.reasoning().to_string(),
                    prompt_tokens,
                    completion_tokens: generated,
                });
                return;
            }
        };
    }

    if !clipped {
        // release a character the length cut sliced in half, then the held tail
        let (r, _c) = ans.finish();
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

    let _ = out.send(Out::Finished {
        text,
        reasoning,
        prompt_tokens,
        completion_tokens: generated,
        finish,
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
        temperature: num_field(body, "temperature", 0.0)? as f32,
        top_k: int_field(body, "top_k", 0)? as usize,
        top_p: num_field(body, "top_p", 1.0)? as f32,
        max_tokens: max_tokens_field(body, cfg)?,
        stop: parse_stop(body.get("stop")),
        seed: body
            .get("seed")
            .filter(|v| !v.is_null())
            .and_then(|v| v.as_u64())
            .unwrap_or(0),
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

    // tools: recognised, not yet wired through
    if is_chat {
        match body.get("tools") {
            Some(Value::Array(a)) if !a.is_empty() => {
                let body = error_body("tools are not supported by this server yet");
                return respond_json(&mut stream, 501, &body);
            }
            _ => {}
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
        let kws = body.get("chat_template_kwargs");
        let kw = |key: &str| -> Option<Value> {
            kws.and_then(|k| k.get(key))
                .filter(|v| !v.is_null())
                .cloned()
        };
        let enable_thinking = match kw("enable_thinking") {
            Some(Value::Bool(b)) => Some(b),
            Some(_) => {
                let body = error_body("enable_thinking must be a boolean");
                return respond_json(&mut stream, 400, &body);
            }
            None => None,
        };
        let reasoning_effort = match kw("reasoning_effort") {
            Some(Value::String(s)) => Some(s),
            Some(_) => {
                let body = error_body("reasoning_effort must be a string");
                return respond_json(&mut stream, 400, &body);
            }
            None => None,
        };
        let opts = ChatOpts {
            add_generation_prompt: true,
            enable_thinking,
            reasoning_effort,
            preserve_thinking: None,
        };
        let segs = match template::build_segments(&messages, None, &opts) {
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
                Ok(Out::Finished {
                    text: _,
                    reasoning: _,
                    prompt_tokens,
                    completion_tokens: ct,
                    finish,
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
                Ok(Out::Delta { .. }) => continue,
                Ok(Out::Finished {
                    text,
                    reasoning,
                    prompt_tokens,
                    completion_tokens,
                    finish,
                }) => {
                    let mut message = json!({"role": "assistant", "content": text});
                    if !reasoning.is_empty() {
                        message
                            .as_object_mut()
                            .unwrap()
                            .insert("reasoning_content".into(), json!(reasoning));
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
                });
                // the session may have been left mid-turn; the next job resets it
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
}
