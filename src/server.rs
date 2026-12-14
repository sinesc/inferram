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
//! for it.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::Arc;
use std::thread;

use serde_json::{json, Value};

use crate::model::{Model, Session};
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
    Delta(String),
    Finished {
        text: String,
        prompt_tokens: usize,
        completion_tokens: usize,
    },
    Failed(String),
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

/// The generation loop, run on the worker thread. Pushes decoded deltas and a
/// final result over `out`. Stop tokens end generation silently; stop strings
/// truncate the final text (already-emitted deltas are not retracted - the
/// prototype documents this).
fn generate_job(model: &Model, sess: &mut Session, tok: &Tokenizer, job: &Job) {
    let out = &job.out;
    let p = &job.params;
    let stop_ids: [u32; 2] = [248046, 248044];
    let mut rng = SplitMix64::new(p.seed);
    let mut ids: Vec<u32> = job.prompt_ids.clone();
    let prompt_tokens = ids.len();

    let mut logits = match model.forward(sess, &ids) {
        Ok(l) => l,
        Err(e) => {
            let _ = out.send(Out::Failed(e.to_string()));
            return;
        }
    };

    let mut generated: Vec<u32> = Vec::new();
    let mut text = String::new();

    loop {
        if generated.len() >= p.max_tokens {
            break;
        }
        // greedy: stop when the argmax is a stop token
        if p.temperature <= 0.0 {
            let argmax = logits
                .iter()
                .enumerate()
                .max_by(|x, y| x.1.partial_cmp(y.1).unwrap())
                .map(|(i, _)| i as u32)
                .unwrap_or(u32::MAX);
            if stop_ids.contains(&argmax) {
                break;
            }
        }
        let next = match crate::sampler::sample(&logits, p.temperature, p.top_k, p.top_p, &mut rng)
        {
            Some(t) => t,
            None => break,
        };
        if stop_ids.contains(&next) {
            break;
        }

        generated.push(next);
        ids.push(next);

        // decode the full sequence each step: token-boundary exact, and n is
        // small (<= ctx). Emit the delta over the previous text.
        let new_text = tok.decode(&generated);
        let delta = if new_text.starts_with(&text) && new_text.len() >= text.len() {
            new_text[text.len()..].to_string()
        } else {
            new_text.clone()
        };
        text = new_text;
        if !delta.is_empty() {
            let _ = out.send(Out::Delta(delta));
        }

        if let Some(pos) = stop_hit(&text, &p.stop) {
            text = text[..pos].to_string();
            break;
        }

        logits = match model.forward(sess, &[next]) {
            Ok(l) => l,
            Err(e) => {
                let _ = out.send(Out::Failed(e.to_string()));
                return;
            }
        };
    }

    let _ = out.send(Out::Finished {
        text,
        prompt_tokens,
        completion_tokens: generated.len(),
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
    match body
        .get("max_tokens")
        .or_else(|| body.get("max_completion_tokens"))
    {
        Some(v) if !v.is_null() => Ok(int_field(body, "max_tokens", 0)? as usize),
        _ => Ok(cfg.max_tokens_default),
    }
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

    let params = match job_params(&body, cfg) {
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
            "prompt of {} tokens exceeds the context limit ({}); the QSA indexer is not implemented",
            prompt_ids.len(),
            cfg.ctx
        ));
        return respond_json(&mut stream, 400, &body);
    }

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

        loop {
            match out_rx.recv() {
                Ok(Out::Delta(d)) => {
                    let chunk = json!({
                        "id": format!("chatcmpl-{}", created),
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": cfg.model_name,
                        "choices": [{"index": 0, "delta": {"content": d}, "finish_reason": null}]
                    });
                    stream.write_all(format!("data: {}\n\n", chunk).as_bytes())?;
                    stream.flush()?;
                }
                Ok(Out::Finished {
                    text: _,
                    prompt_tokens,
                    completion_tokens: ct,
                }) => {
                    let final_chunk = json!({
                        "id": format!("chatcmpl-{}", created),
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": cfg.model_name,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                        "usage": {
                            "prompt_tokens": prompt_tokens,
                            "completion_tokens": ct,
                            "total_tokens": prompt_tokens + ct,
                        }
                    });
                    stream.write_all(format!("data: {}\n\n", final_chunk).as_bytes())?;
                    stream.write_all(b"data: [DONE]\n\n")?;
                    stream.flush()?;
                    return Ok(());
                }
                Ok(Out::Failed(e)) => {
                    let chunk = json!({"error": {"message": e}});
                    stream.write_all(format!("data: {}\n\n", chunk).as_bytes())?;
                    stream.flush()?;
                    return Ok(());
                }
                Err(_) => return Ok(()),
            }
        }
    } else {
        loop {
            match out_rx.recv() {
                Ok(Out::Delta(_)) => continue,
                Ok(Out::Finished {
                    text,
                    prompt_tokens,
                    completion_tokens,
                }) => {
                    let resp = json!({
                        "id": format!("chatcmpl-{}", created),
                        "object": "chat.completion",
                        "created": created,
                        "model": cfg.model_name,
                        "choices": [{
                            "index": 0,
                            "message": {"role": "assistant", "content": text},
                            "finish_reason": "stop",
                        }],
                        "usage": {
                            "prompt_tokens": prompt_tokens,
                            "completion_tokens": completion_tokens,
                            "total_tokens": prompt_tokens + completion_tokens,
                        }
                    });
                    return respond_json(&mut stream, 200, &resp);
                }
                Ok(Out::Failed(e)) => {
                    let body = error_body(&e);
                    return respond_json(&mut stream, 500, &body);
                }
                Err(_) => return Ok(()),
            }
        }
    }
}

// ---- entry point ---------------------------------------------------------------------------------

pub fn run(cfg: ServerConfig, model: Model, tok: Tokenizer) -> std::io::Result<()> {
    let tok = Arc::new(tok);
    let listener = TcpListener::bind((cfg.host.as_str(), cfg.port))?;
    eprintln!(
        "inferram server listening on http://{}:{}/ (model {})",
        cfg.host, cfg.port, cfg.model_name
    );

    let (job_tx, job_rx): (Sender<Job>, Receiver<Job>) = mpsc::channel();

    // worker: owns the model + session, runs generation jobs serially
    let tok_worker = tok.clone();
    thread::spawn(move || {
        let mut sess = match Session::new(&model.arch, cfg.ctx) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("FATAL: session alloc: {}", e);
                return;
            }
        };
        while let Ok(job) = job_rx.recv() {
            generate_job(&model, &mut sess, &tok_worker, &job);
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
