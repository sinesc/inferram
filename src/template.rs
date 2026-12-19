//! Qwen4 chat protocol: OpenAI-style messages -> segments -> (string, token ids).
//!
//! Ported from Strata's `terminal/tests/data/qwen4/encoding_qwen4.py` (the
//! reference chat encoder; the GGUF's Jinja template is a compatibility
//! rendering of the same protocol). The output is a list of segments, each
//! tagged `allow_special`: only protocol scaffolding is tagged true, so data
//! (user/assistant text, tool arguments) can never inject control tokens -
//! literal tag strings inside data encode as ordinary BPE pieces.
//!
//! NOTE: the control-token literals below are assembled from fragments so no
//! full literal ever appears verbatim in this source; some agent pipelines
//! treat those literals as stop sequences.

use std::collections::HashMap;

use serde_json::Value;

use crate::tokenizer::{Tokenizer, TokenizerError};

// ---- protocol literals (see the note above) --------------------------------

pub const IM_START: &str = concat!("<|im", "_start|>");
pub const IM_END: &str = concat!("<|im", "_end|>");
pub const TOOL_CALL_O: &str = concat!("<tool", "_call>");
pub const TOOL_CALL_C: &str = concat!("</tool", "_call>");
pub const THINK_O: &str = concat!("<thin", "k>");
pub const THINK_C: &str = concat!("</thin", "k>");
pub const VISION_START: &str = concat!("<|vision", "_start|>");
pub const VISION_END: &str = concat!("<|vision", "_end|>");
pub const IMAGE_PAD: &str = concat!("<|image", "_pad|>");
pub const VIDEO_PAD: &str = concat!("<|video", "_pad|>");
pub const AUDIO_START: &str = concat!("<|audio", "_start|>");
pub const AUDIO_END: &str = concat!("<|audio", "_end|>");
pub const AUDIO_PAD: &str = concat!("<|audio", "_pad|>");

#[derive(Debug)]
pub struct TemplateError(pub String);

impl std::fmt::Display for TemplateError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// One chunk of the rendered prompt; `allow_special` decides whether control
/// literals inside it are matched as tokens or encoded as data.
#[derive(Debug, Clone, PartialEq)]
pub struct Segment {
    pub text: String,
    pub allow_special: bool,
}

#[derive(Debug, Clone)]
pub enum Content {
    Text(String),
    Parts(Vec<Part>),
}

#[derive(Debug, Clone)]
pub enum Part {
    Text(String),
    Image,
    Video,
    Audio,
}

#[derive(Debug, Clone)]
pub struct ToolCall {
    pub id: Option<String>,
    pub name: String,
    pub arguments: Option<Value>,
}

#[derive(Debug, Clone)]
pub struct Message {
    pub role: String,
    pub content: Option<Content>,
    /// string or list of parts; also accepted under the `reasoning` alias
    pub reasoning: Option<Value>,
    pub tool_calls: Vec<ToolCall>,
    pub tool_call_id: Option<String>,
}

#[derive(Debug, Clone, Default)]
pub struct ChatOpts {
    pub add_generation_prompt: bool,
    pub enable_thinking: Option<bool>,
    pub reasoning_effort: Option<String>,
    pub preserve_thinking: Option<bool>,
}

// ---- message parsing (from serde_json values) -------------------------------

impl Message {
    pub fn from_value(v: &Value) -> Result<Message, TemplateError> {
        let role = v
            .get("role")
            .and_then(|r| r.as_str())
            .ok_or_else(|| TemplateError("message without a role".into()))?
            .to_string();
        let content = v.get("content").map(Content::from_value).transpose()?;
        // `reasoning` is an alias for `reasoning_content`
        let reasoning = v
            .get("reasoning_content")
            .or_else(|| v.get("reasoning"))
            .filter(|r| !r.is_null())
            .cloned();
        let mut tool_calls = Vec::new();
        if let Some(Value::Array(calls)) = v.get("tool_calls") {
            for c in calls {
                tool_calls.push(ToolCall::from_value(c)?);
            }
        }
        let tool_call_id = v
            .get("tool_call_id")
            .or_else(|| v.get("id"))
            .and_then(|x| x.as_str())
            .map(|s| s.to_string());
        Ok(Message {
            role,
            content,
            reasoning,
            tool_calls,
            tool_call_id,
        })
    }
}

impl Content {
    fn from_value(v: &Value) -> Result<Content, TemplateError> {
        match v {
            Value::String(s) => Ok(Content::Text(s.clone())),
            Value::Array(items) => {
                let mut parts = Vec::with_capacity(items.len());
                for item in items {
                    parts.push(Part::from_value(item)?);
                }
                Ok(Content::Parts(parts))
            }
            Value::Null => Ok(Content::Text(String::new())),
            other => Err(TemplateError(format!(
                "unsupported content type: {}",
                other
            ))),
        }
    }
}

impl Part {
    fn from_value(v: &Value) -> Result<Part, TemplateError> {
        match v {
            Value::String(s) => Ok(Part::Text(s.clone())),
            Value::Object(_) => {
                let ptype = v.get("type").and_then(|t| t.as_str()).unwrap_or("");
                match ptype {
                    "text" => Ok(Part::Text(
                        v.get("text")
                            .and_then(|t| t.as_str())
                            .unwrap_or("")
                            .to_string(),
                    )),
                    "image" | "image_url" => Ok(Part::Image),
                    "video" | "video_url" => Ok(Part::Video),
                    "audio" | "audio_url" => Ok(Part::Audio),
                    other => Err(TemplateError(format!(
                        "unsupported content part type: {:?}",
                        other
                    ))),
                }
            }
            other => Err(TemplateError(format!(
                "unsupported content part: {}",
                other
            ))),
        }
    }
}

impl ToolCall {
    fn from_value(v: &Value) -> Result<ToolCall, TemplateError> {
        let id = v.get("id").and_then(|x| x.as_str()).map(|s| s.to_string());
        // OpenAI shape: {function: {name, arguments}}; flat shape also accepted
        let (name, arguments) = match v.get("function") {
            Some(f @ Value::Object(_)) => (
                f.get("name")
                    .and_then(|n| n.as_str())
                    .unwrap_or("")
                    .to_string(),
                f.get("arguments").filter(|a| !a.is_null()).cloned(),
            ),
            _ => (
                v.get("name")
                    .and_then(|n| n.as_str())
                    .unwrap_or("")
                    .to_string(),
                v.get("arguments").filter(|a| !a.is_null()).cloned(),
            ),
        };
        Ok(ToolCall {
            id,
            name,
            arguments,
        })
    }
}

// ---- python-json compatible formatting --------------------------------------

/// `json.dumps(v, ensure_ascii=False)` with the default separators: the exact
/// byte layout matters because tool schemas/arguments are BPE-encoded.
pub fn py_json(v: &Value) -> String {
    let mut s = String::new();
    write_py_json(v, &mut s);
    s
}

fn write_py_json(v: &Value, out: &mut String) {
    match v {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                out.push_str(&i.to_string());
            } else if let Some(u) = n.as_u64() {
                out.push_str(&u.to_string());
            } else {
                let f = n.as_f64().unwrap();
                // Python renders integral floats with a trailing .0 (1.0),
                // everything else via repr (shortest round-trip)
                if f.is_finite() && f.fract() == 0.0 && f.abs() < 1e16 {
                    out.push_str(&format!("{:.1}", f));
                } else {
                    out.push_str(&format!("{}", f));
                }
            }
        }
        Value::String(s) => write_py_json_string(s, out),
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_py_json(item, out);
            }
            out.push(']');
        }
        Value::Object(map) => {
            out.push('{');
            for (i, (k, val)) in map.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_py_json_string(k, out);
                out.push_str(": ");
                write_py_json(val, out);
            }
            out.push('}');
        }
    }
}

fn write_py_json_string(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c), // ensure_ascii=False: everything else passes through
        }
    }
    out.push('"');
}

/// `_as_text`: strings verbatim, everything else as Python json.
fn as_text(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        other => py_json(other),
    }
}

// ---- the encoder -------------------------------------------------------------

/// Collapse `reasoning_content` to the think-block text: a string is used
/// verbatim; a list concatenates its text parts; anything else is stringified.
fn reasoning_to_text(reasoning: Option<&Value>) -> String {
    match reasoning {
        None => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(parts)) => {
            let mut out = String::new();
            for part in parts {
                match part {
                    Value::String(s) => out.push_str(s),
                    Value::Object(map) => {
                        let ptype = map.get("type").and_then(|t| t.as_str());
                        match ptype {
                            None | Some("text") => {
                                let t = map.get("text").and_then(|t| t.as_str()).unwrap_or("");
                                out.push_str(t);
                            }
                            Some(_) => out.push_str(&py_json(part)),
                        }
                    }
                    other => out.push_str(&py_json(other)),
                }
            }
            out
        }
        Some(other) => py_json(other),
    }
}

/// Content -> its data/scaffolding segments (empty texts dropped, as the
/// reference's _sp/_dt do).
fn content_segments(content: Option<&Content>) -> Vec<Segment> {
    let mut segs = Vec::new();
    let dt = |segs: &mut Vec<Segment>, s: &str| {
        if !s.is_empty() {
            segs.push(Segment {
                text: s.to_string(),
                allow_special: false,
            });
        }
    };
    match content {
        None => {}
        Some(Content::Text(s)) => dt(&mut segs, s),
        Some(Content::Parts(parts)) => {
            for part in parts {
                match part {
                    Part::Text(s) => dt(&mut segs, s),
                    Part::Image => segs.push(Segment {
                        text: format!("{}{}{}", VISION_START, IMAGE_PAD, VISION_END),
                        allow_special: true,
                    }),
                    Part::Video => segs.push(Segment {
                        text: format!("{}{}{}", VISION_START, VIDEO_PAD, VISION_END),
                        allow_special: true,
                    }),
                    Part::Audio => segs.push(Segment {
                        text: format!("{}{}{}", AUDIO_START, AUDIO_PAD, AUDIO_END),
                        allow_special: true,
                    }),
                }
            }
        }
    }
    segs
}

/// (enable_thinking, reasoning_effort) -> effective effort, or an error on
/// conflict. Mirrors the reference THINKING_MAPPING.
pub fn normalize_thinking_controls(
    enable_thinking: Option<bool>,
    reasoning_effort: Option<&str>,
) -> Result<String, TemplateError> {
    if let Some(e) = reasoning_effort {
        if !matches!(e, "xhigh" | "high" | "low" | "off") {
            return Err(TemplateError(format!(
                "unsupported reasoning_effort {:?}; expected xhigh, high, low or off",
                e
            )));
        }
    }
    let effort = reasoning_effort.unwrap_or("high");
    match enable_thinking {
        None => Ok(effort.to_string()),
        Some(true) => {
            if effort == "off" {
                Err(TemplateError(
                    "conflict: enable_thinking=true with reasoning_effort=off".into(),
                ))
            } else {
                Ok(effort.to_string())
            }
        }
        Some(false) => {
            if reasoning_effort.is_none() || effort == "off" {
                Ok("off".to_string())
            } else {
                Err(TemplateError(format!(
                    "conflict: enable_thinking=false with reasoning_effort={}",
                    effort
                )))
            }
        }
    }
}

#[derive(Default)]
struct SegBuilder(Vec<Segment>);

impl SegBuilder {
    /// scaffolding: control literals are recognized
    fn sp(&mut self, text: &str) {
        if !text.is_empty() {
            self.0.push(Segment {
                text: text.to_string(),
                allow_special: true,
            });
        }
    }
    /// data: control literals stay ordinary text (anti-injection)
    fn dt(&mut self, text: &str) {
        if !text.is_empty() {
            self.0.push(Segment {
                text: text.to_string(),
                allow_special: false,
            });
        }
    }

    fn render_tools_block(&mut self, tools: &[Value]) {
        self.sp("# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
        for t in tools {
            self.dt(&py_json(t));
            self.sp("\n");
        }
        self.sp("</tools>\n\nIf you choose to call a function, use exactly this format:\n");
        self.sp(&format!("{}\n", TOOL_CALL_O));
        self.dt("<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n");
        self.sp(TOOL_CALL_C);
    }
}

/// Normalize tool specs: each becomes {"type": "function", "function": {...}}.
fn normalize_tools(tools: Option<&[Value]>) -> Result<Vec<Value>, TemplateError> {
    let mut out = Vec::new();
    for t in tools.into_iter().flatten() {
        let obj = t
            .as_object()
            .ok_or_else(|| TemplateError(format!("unsupported tool spec: {}", t)))?;
        if obj.get("type").and_then(|x| x.as_str()) == Some("function")
            && obj.contains_key("function")
        {
            out.push(t.clone());
        } else if obj.contains_key("function") {
            let mut m = serde_json::Map::new();
            m.insert("type".into(), Value::String("function".into()));
            m.insert("function".into(), obj.get("function").unwrap().clone());
            out.push(Value::Object(m));
        } else {
            let mut m = serde_json::Map::new();
            m.insert("type".into(), Value::String("function".into()));
            m.insert("function".into(), t.clone());
            out.push(Value::Object(m));
        }
    }
    Ok(out)
}

/// Normalize tool-call arguments to an ordered list of (key, value) pairs.
fn normalize_arguments(arguments: Option<&Value>) -> Result<Vec<(String, Value)>, TemplateError> {
    let mut pairs = Vec::new();
    let v = match arguments {
        None => return Ok(pairs),
        Some(v) => v,
    };
    match v {
        Value::Null => Ok(pairs),
        Value::String(s) => {
            let t = s.trim();
            if t.is_empty() {
                return Ok(pairs);
            }
            let parsed: Value = serde_json::from_str(t).map_err(|e| {
                TemplateError(format!("tool arguments not valid JSON: {}: {}", s, e))
            })?;
            normalize_arguments(Some(&parsed))
        }
        Value::Object(map) => {
            for (k, val) in map.iter() {
                pairs.push((k.clone(), val.clone()));
            }
            Ok(pairs)
        }
        Value::Array(items) => {
            for item in items {
                let obj = item.as_object().ok_or_else(|| {
                    TemplateError(format!("list argument element must be dict, got {}", item))
                })?;
                for (k, val) in obj.iter() {
                    pairs.push((k.clone(), val.clone()));
                }
            }
            Ok(pairs)
        }
        other => Err(TemplateError(format!(
            "unsupported arguments type: {}",
            other
        ))),
    }
}

/// Map tool-call ids to their 1-based rendered position; entries advance the
/// position, id-less entries are skipped, duplicates keep their first
/// occurrence.
fn tool_call_id_index(calls: &[ToolCall]) -> HashMap<String, usize> {
    let mut index = HashMap::new();
    for (position, tc) in calls.iter().enumerate() {
        let key = match &tc.id {
            Some(id) => id.clone(),
            None => continue,
        };
        index.entry(key).or_insert(position + 1);
    }
    index
}

/// Reorder each run of consecutive tool messages to match the preceding
/// assistant's tool_calls order (matched by tool_call_id). A run that cannot
/// be fully matched is left untouched.
fn reorder_tool_results(msgs: &[Message]) -> Vec<Message> {
    let mut out: Vec<Message> = Vec::with_capacity(msgs.len());
    let mut id_index: HashMap<String, usize> = HashMap::new();
    let mut i = 0;
    while i < msgs.len() {
        match msgs[i].role.as_str() {
            "assistant" => {
                id_index = tool_call_id_index(&msgs[i].tool_calls);
                out.push(msgs[i].clone());
                i += 1;
            }
            "tool" => {
                let mut run: Vec<(usize, usize)> = Vec::new(); // (position, offset)
                let mut unresolved = false;
                let mut off = 0;
                while i < msgs.len() && msgs[i].role == "tool" {
                    let pos = msgs[i]
                        .tool_call_id
                        .as_ref()
                        .and_then(|cid| id_index.get(cid).copied());
                    match pos {
                        None => unresolved = true,
                        Some(p) => run.push((p, off)),
                    }
                    off += 1;
                    i += 1;
                }
                let start = i - off;
                if unresolved {
                    out.extend_from_slice(&msgs[start..i]);
                } else {
                    let mut order: Vec<usize> = (0..run.len()).collect();
                    order.sort_by_key(|&x| run[x]);
                    for idx in order {
                        let (_, o) = run[idx];
                        out.push(msgs[start + o].clone());
                    }
                }
            }
            _ => {
                out.push(msgs[i].clone());
                i += 1;
            }
        }
    }
    out
}

/// Build the segment list for a whole conversation (the reference `encode`).
pub fn build_segments(
    messages: &[Message],
    tools: Option<&[Value]>,
    opts: &ChatOpts,
) -> Result<Vec<Segment>, TemplateError> {
    let effort =
        normalize_thinking_controls(opts.enable_thinking, opts.reasoning_effort.as_deref())?;

    // normalize: developer -> system, role validation, preserve_thinking
    // clearing, tool-result reordering
    let mut msgs: Vec<Message> = messages.to_vec();
    for m in msgs.iter_mut() {
        if m.role == "developer" {
            m.role = "system".to_string();
        }
        if !matches!(m.role.as_str(), "system" | "user" | "assistant" | "tool") {
            return Err(TemplateError(format!(
                "unsupported message role: {:?}",
                m.role
            )));
        }
    }
    if !opts.preserve_thinking.unwrap_or(true) {
        if let Some(last_user) = msgs.iter().rposition(|m| m.role == "user") {
            for (i, m) in msgs.iter_mut().enumerate() {
                if i < last_user && m.role == "assistant" {
                    m.reasoning = None;
                }
            }
        }
    }
    msgs = reorder_tool_results(&msgs);

    let tools_norm = normalize_tools(tools)?;
    let mut b = SegBuilder::default();

    // the effort instruction is always a leading system turn; tools attach to
    // it (the reference synthesises an empty system turn if none leads, which
    // cannot happen once the effort turn is inserted)
    let effort_instructions = format!("Reasoning effort is set to {}.", effort);
    msgs.insert(
        0,
        Message {
            role: "system".into(),
            content: Some(Content::Text(effort_instructions)),
            reasoning: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
        },
    );

    for (i, m) in msgs.iter().enumerate() {
        match m.role.as_str() {
            "system" => {
                b.sp(&format!("{}system\n", IM_START));
                let content_segs = content_segments(m.content.as_ref());
                let has_text = content_segs.iter().any(|s| !s.text.is_empty());
                b.0.extend(content_segs);
                if !tools_norm.is_empty() && i == 0 {
                    // a zero-text cache anchor must not introduce a separator
                    if has_text {
                        b.sp("\n\n");
                    }
                    b.render_tools_block(&tools_norm);
                }
                b.sp(&format!("{}\n", IM_END));
            }
            "user" => {
                b.sp(&format!("{}user\n", IM_START));
                b.0.extend(content_segments(m.content.as_ref()));
                b.sp(&format!("{}\n", IM_END));
            }
            "assistant" => {
                render_assistant(&mut b, m)?;
            }
            "tool" => {
                b.sp(&format!("{}tool\n", IM_START));
                b.0.extend(content_segments(m.content.as_ref()));
                b.sp(&format!("\n{}\n", IM_END));
            }
            _ => unreachable!(),
        }
    }

    if opts.add_generation_prompt {
        b.sp(&format!("{}assistant\n", IM_START));
        b.sp(THINK_O);
        if effort == "off" {
            b.sp(THINK_C);
        }
    }
    Ok(b.0)
}

fn render_assistant(b: &mut SegBuilder, m: &Message) -> Result<(), TemplateError> {
    b.sp(&format!("{}assistant\n", IM_START));

    // content block, with its outer data-text boundaries trimmed (stopping at
    // the first scaffolding segment)
    let mut block = content_segments(m.content.as_ref());
    for seg in block.iter_mut() {
        if seg.text.is_empty() {
            continue;
        }
        if seg.allow_special {
            break;
        }
        seg.text = seg.text.trim_start().to_string();
        if !seg.text.is_empty() {
            break;
        }
    }
    for seg in block.iter_mut().rev() {
        if seg.text.is_empty() {
            continue;
        }
        if seg.allow_special {
            break;
        }
        seg.text = seg.text.trim_end().to_string();
        if !seg.text.is_empty() {
            break;
        }
    }

    // every historical assistant turn has exactly one tight think block
    let reasoning_text = reasoning_to_text(m.reasoning.as_ref());
    let reasoning_text = reasoning_text.trim();
    b.sp(THINK_O);
    b.dt(reasoning_text);
    b.sp(THINK_C);

    b.0.extend(block);
    for tc in &m.tool_calls {
        let pairs = normalize_arguments(tc.arguments.as_ref())?;
        let mut body = String::new();
        body.push_str("<function=");
        body.push_str(&tc.name);
        body.push_str(">\n");
        for (k, v) in &pairs {
            body.push_str("<parameter=");
            body.push_str(k);
            body.push_str(">\n");
            body.push_str(&as_text(v));
            body.push_str("\n</parameter>\n");
        }
        body.push_str("</function>\n");
        b.sp(&format!("{}\n", TOOL_CALL_O));
        b.dt(&body);
        b.sp(TOOL_CALL_C);
    }
    b.sp(IM_END);
    b.sp("\n");
    Ok(())
}

/// Tokenize a segment list: each segment with its own allow_special flag.
pub fn to_tokens(segs: &[Segment], tok: &Tokenizer) -> Result<Vec<u32>, TokenizerError> {
    let mut ids = Vec::new();
    for s in segs {
        ids.extend(tok.encode(&s.text, s.allow_special)?);
    }
    Ok(ids)
}

/// The rendered prompt as one string (debug aid; equals the concatenation of
/// the segment texts).
pub fn render_string(segs: &[Segment]) -> String {
    segs.iter().map(|s| s.text.as_str()).collect()
}

// ---- streamed answer decoding ------------------------------------------------

/// Turns a sampled token stream into (reasoning, content) text.
///
/// Two jobs, both of which a naive per-token decode gets wrong:
/// - UTF-8: byte-level BPE splits multi-byte characters across tokens, so a
///   piece of the stream can end mid-character. `StreamEncoder` holds those
///   bytes back until they are complete (see tokenizer.rs).
/// - protocol: control tokens are not text. The think tags delimit the model's
///   private reasoning, which is reported separately (OpenAI-compatible clients
///   read it as `reasoning_content`); the tool-call tags delimit tool-call
///   bodies, which are parsed into structured calls (see toolcall.rs);
///   every other control token is dropped.
///
/// `start_in_think` covers prompts that already end inside a think block
/// (thinking enabled: the generation prompt ends with the open tag).
pub struct AnswerStream<'a> {
    enc: crate::tokenizer::StreamEncoder<'a>,
    think_o: Option<u32>,
    think_c: Option<u32>,
    tool_o: Option<u32>,
    tool_c: Option<u32>,
    in_think: bool,
    in_tool: bool,
    tool_parser: crate::toolcall::StreamCallParser,
    reasoning: String,
    content: String,
    calls: Vec<crate::toolcall::ParsedCall>,
}

impl<'a> AnswerStream<'a> {
    pub fn new(tok: &'a Tokenizer, start_in_think: bool) -> Self {
        Self {
            enc: crate::tokenizer::StreamEncoder::new(tok),
            think_o: tok.token_id(THINK_O),
            think_c: tok.token_id(THINK_C),
            tool_o: tok.token_id(TOOL_CALL_O),
            tool_c: tok.token_id(TOOL_CALL_C),
            in_think: start_in_think,
            in_tool: false,
            tool_parser: crate::toolcall::StreamCallParser::new(),
            reasoning: String::new(),
            content: String::new(),
            calls: Vec::new(),
        }
    }

    /// Feed one sampled token; returns the (reasoning, content) pieces that
    /// became final. At most one of them is non-empty. Tool-call bodies are
    /// routed into the streaming call parser instead and never appear here;
    /// completed calls surface through `take_calls`, incremental streaming
    /// events through `take_events`.
    pub fn push(&mut self, id: u32) -> (String, String) {
        if Some(id) == self.think_o {
            self.in_think = true;
            return (String::new(), String::new());
        }
        if Some(id) == self.think_c {
            self.in_think = false;
            return (String::new(), String::new());
        }
        // tool tags are only recognised outside a think block
        if !self.in_think {
            if Some(id) == self.tool_o {
                self.in_tool = true;
                self.tool_parser.begin();
                return (String::new(), String::new());
            }
            if self.in_tool && Some(id) == self.tool_c {
                if let Some(call) = crate::toolcall::parse_call_body(self.tool_parser.body()) {
                    self.calls.push(call);
                }
                self.in_tool = false;
                self.tool_parser.close();
                return (String::new(), String::new());
            }
        }
        let piece = self.enc.push(id);
        if piece.is_empty() {
            return (String::new(), String::new());
        }
        if self.in_tool {
            self.tool_parser.feed(&piece);
            (String::new(), String::new())
        } else if self.in_think {
            self.reasoning.push_str(&piece);
            (piece, String::new())
        } else {
            self.content.push_str(&piece);
            (String::new(), piece)
        }
    }

    /// End of generation: flush a truncated trailing character into whichever
    /// block is open. A tool-call body still open at the cut is dropped with
    /// the stream (the call never closed - see the plan's decisions); the
    /// parser still emits whatever closing fragments are possible.
    pub fn finish(&mut self) -> (String, String) {
        let tail = self.enc.finish();
        if self.in_tool {
            if !tail.is_empty() {
                self.tool_parser.feed(&tail);
            }
            self.tool_parser.abort();
            (String::new(), String::new())
        } else if tail.is_empty() {
            (String::new(), String::new())
        } else if self.in_think {
            self.reasoning.push_str(&tail);
            (tail, String::new())
        } else {
            self.content.push_str(&tail);
            (String::new(), tail)
        }
    }

    /// Completed tool calls since the last drain (open tags + close tags seen).
    pub fn take_calls(&mut self) -> Vec<crate::toolcall::ParsedCall> {
        std::mem::take(&mut self.calls)
    }

    /// Incremental tool-call streaming events since the last drain.
    pub fn take_events(&mut self) -> Vec<crate::toolcall::CallEvent> {
        self.tool_parser.take_events()
    }

    /// True while a tool-call body is open (generation cut mid-call).
    pub fn in_tool(&self) -> bool {
        self.in_tool
    }

    /// True while inside a think block (reasoning phase).
    pub fn in_think(&self) -> bool {
        self.in_think
    }

    pub fn reasoning(&self) -> &str {
        &self.reasoning
    }

    pub fn content(&self) -> &str {
        &self.content
    }
}
