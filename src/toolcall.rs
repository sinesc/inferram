//! Qwen4 tool-call wire-format parser.
//!
//! The model emits one block per call between the tool-call open/close
//! control tokens (single vocab tokens, intercepted at token level by
//! `template::AnswerStream`). This module parses only the BODY between those
//! tags:
//!
//! ```text
//! <function=NAME>
//! <parameter=KEY>
//! VALUE
//! </parameter>
//! </function>
//! ```
//!
//! A port of the non-streaming behaviour of Strata's
//! `terminal/tests/data/qwen4/qwen4_detector.py` (`_decode_call` /
//! `_ARG_RE`), minus its schema-aware value decoding: values are plain JSON
//! when they parse, raw strings otherwise (see
//! dev/plans/tool-call-support-plan.md).

use serde_json::{Map, Value};

/// One parsed tool call. `arguments` is always a JSON object (ordered via
/// the crate's `preserve_order` feature, so re-rendering is byte-stable).
#[derive(Debug, Clone, PartialEq)]
pub struct ParsedCall {
    pub name: String,
    pub arguments: Value,
}

const FUNC_PREFIX: &str = "<function=";
const FUNC_CLOSE: &str = "</function>";
const PARAM_PREFIX: &str = "<parameter=";
const PARAM_CLOSE: &str = "</parameter>";

/// A parameter value: JSON when the trimmed text parses as JSON, else the
/// raw text as a string.
fn decode_value(raw: &str) -> Value {
    match serde_json::from_str::<Value>(raw.trim()) {
        Ok(v) => v,
        Err(_) => Value::String(raw.to_string()),
    }
}

/// Parse one call body (the text between the open and close tags).
///
/// The first non-blank line must be exactly `<function=NAME>`; parameter
/// blocks follow as `<parameter=KEY>` lines whose value runs to the next
/// `</parameter>` line. Lines that are neither (stray text) are ignored,
/// mirroring the reference's regex scan. Returns `None` when there is no
/// function header or an empty name - the reference drops such calls too.
pub fn parse_call_body(body: &str) -> Option<ParsedCall> {
    let body = body.replace("\r\n", "\n");
    let lines: Vec<&str> = body.split('\n').collect();
    let mut i = 0usize;

    // function header: the first non-blank line
    let header = loop {
        if i >= lines.len() {
            return None;
        }
        let t = lines[i].trim();
        i += 1;
        if !t.is_empty() {
            break t;
        }
    };
    if !header.starts_with(FUNC_PREFIX) {
        return None;
    }
    let name = header
        .strip_prefix(FUNC_PREFIX)?
        .strip_suffix('>')?
        .trim()
        .to_string();
    if name.is_empty() {
        return None;
    }

    let mut map = Map::new();
    while i < lines.len() {
        let t = lines[i].trim();
        i += 1;
        if t.is_empty() {
            continue;
        }
        if t == FUNC_CLOSE {
            break;
        }
        if let Some(rest) = t.strip_prefix(PARAM_PREFIX) {
            // a key line without '>' is not a parameter match; the reference's
            // regex scan skips such regions rather than failing the call
            let (key, _) = match rest.split_once('>') {
                Some(k) => k,
                None => continue,
            };
            let key = key.trim().to_string();
            // value: following lines up to the closing tag line
            let mut vlines: Vec<&str> = Vec::new();
            while i < lines.len() {
                let vt = lines[i];
                i += 1;
                if vt.trim() == PARAM_CLOSE {
                    break;
                }
                vlines.push(vt);
            }
            map.insert(key, decode_value(&vlines.join("\n")));
        }
        // any other line: stray text between parameters, ignored
    }

    Some(ParsedCall {
        name,
        arguments: Value::Object(map),
    })
}

// ---- streaming parser ----------------------------------------------------------------------

/// Event emitted by [`StreamCallParser`].
#[derive(Debug, Clone, PartialEq)]
pub enum CallEvent {
    /// the `<function=NAME>` header line completed
    Start { name: String },
    /// fragment to append to the call's arguments JSON string
    Args { fragment: String },
}

#[derive(Debug, PartialEq)]
enum PState {
    Header,
    Params,
    Value,
    Done,
}

#[derive(Debug, PartialEq, Clone, Copy)]
enum Mode {
    Json,
    Str,
}

/// Does this char unambiguously start a JSON value? (First-word heuristic,
/// dev/plans/tool-call-streaming-plan.md.)
fn is_json_start(ch: char) -> bool {
    matches!(ch, '{' | '[' | '"' | '-') || ch.is_ascii_digit()
}

/// JSON string escape of `s` without the surrounding quotes; serde escapes
/// pass non-ASCII through, matching `template::py_json`.
fn json_escape(s: &str) -> String {
    let v =
        serde_json::to_string(&Value::String(s.to_string())).expect("a string always serializes");
    v[1..v.len() - 1].to_string()
}

/// Incremental parser for one call body: consumes the same text pieces
/// `AnswerStream` routes into the body and emits `Start`/`Args` events.
/// The concatenated `Args` fragments parse to the same `Value` as
/// `parse_call_body` (value equality; not byte-identical to `py_json`).
pub struct StreamCallParser {
    body: String,
    events: Vec<CallEvent>,
    frag: String,
    state: PState,
    dead: bool,
    obj_open: bool,
    nparams: usize,
    line: String,
    key: String,
    mode: Option<Mode>,
    word: String,
    pending_ws: String,
    close_buf: Option<String>,
    close_done: bool,
    line_start: bool,
}

impl Default for StreamCallParser {
    fn default() -> Self {
        Self::new()
    }
}

impl StreamCallParser {
    pub fn new() -> Self {
        Self {
            body: String::new(),
            events: Vec::new(),
            frag: String::new(),
            state: PState::Header,
            dead: false,
            obj_open: false,
            nparams: 0,
            line: String::new(),
            key: String::new(),
            mode: None,
            word: String::new(),
            pending_ws: String::new(),
            close_buf: None,
            close_done: false,
            line_start: true,
        }
    }

    /// TOOL_CALL_O token: start a new call. Events from earlier calls in the
    /// same stream are kept.
    pub fn begin(&mut self) {
        self.flush_frag();
        let events = std::mem::take(&mut self.events);
        *self = Self::new();
        self.events = events;
    }

    /// One decoded text piece of the body (whole UTF-8 chars, as produced by
    /// `tokenizer::StreamEncoder`).
    pub fn feed(&mut self, piece: &str) {
        self.body.push_str(piece);
        if self.dead {
            return;
        }
        for ch in piece.chars() {
            self.step(ch);
        }
    }

    /// Drain pending events (pending argument fragments are flushed first).
    pub fn take_events(&mut self) -> Vec<CallEvent> {
        self.flush_frag();
        std::mem::take(&mut self.events)
    }

    /// Full body text seen so far, for the final `parse_call_body` pass.
    pub fn body(&self) -> &str {
        &self.body
    }

    /// End of the call (TOOL_CALL_C token, or a generation cut): close the
    /// arguments object as far as it is closeable. String values and
    /// between-parameter cuts yield valid partial JSON; a partial JSON-mode
    /// value cannot be repaired and is left unparseable (clients discard the
    /// call unless finish_reason is "tool_calls").
    pub fn close(&mut self) {
        if !self.dead && self.obj_open {
            if self.state == PState::Value {
                match self.mode {
                    Some(Mode::Str) => {
                        let cut = self.pending_ws.rfind('\n').unwrap_or(self.pending_ws.len());
                        if cut > 0 {
                            self.emit_args(&json_escape(&self.pending_ws[..cut]));
                        }
                        self.emit_args("\"}");
                    }
                    Some(Mode::Json) => {
                        // a partial raw JSON value cannot be repaired
                    }
                    None => {
                        // no value char was ever streamed: the parameter is
                        // dropped, like parse_call_body drops unclosed ones
                        self.emit_args("}");
                    }
                }
            } else {
                self.emit_args("}");
            }
            self.obj_open = false;
        }
        self.state = PState::Done;
    }

    /// Generation cut mid-body: same closing policy as `close()`.
    pub fn abort(&mut self) {
        self.close();
    }

    fn step(&mut self, ch: char) {
        match self.state {
            PState::Header => {
                if ch != '\n' {
                    self.line.push(ch);
                    return;
                }
                let line = std::mem::take(&mut self.line);
                let t = line.trim();
                if t.is_empty() {
                    return;
                }
                let name = t
                    .strip_prefix(FUNC_PREFIX)
                    .and_then(|r| r.strip_suffix('>'))
                    .map(|n| n.trim().to_string())
                    .filter(|n| !n.is_empty());
                match name {
                    Some(n) => {
                        self.emit_start(n);
                        self.emit_args("{");
                        self.obj_open = true;
                        self.state = PState::Params;
                    }
                    None => self.dead = true,
                }
            }
            PState::Params => {
                if ch != '\n' {
                    self.line.push(ch);
                    return;
                }
                let line = std::mem::take(&mut self.line);
                let t = line.trim();
                if t.is_empty() {
                    return;
                }
                if t == FUNC_CLOSE {
                    self.emit_args("}");
                    self.obj_open = false;
                    self.state = PState::Done;
                    return;
                }
                if let Some(rest) = t.strip_prefix(PARAM_PREFIX) {
                    // a key line without '>' is skipped, like the reference
                    if let Some((k, _)) = rest.split_once('>') {
                        self.key = k.trim().to_string();
                        self.mode = None;
                        self.word.clear();
                        self.pending_ws.clear();
                        self.close_buf = None;
                        self.close_done = false;
                        self.line_start = true;
                        self.state = PState::Value;
                    }
                }
                // any other line: stray text between parameters, ignored
            }
            PState::Value => self.value_step(ch),
            PState::Done => {}
        }
    }

    fn value_step(&mut self, ch: char) {
        if let Some(buf) = self.close_buf.as_mut() {
            if !self.close_done {
                let expect = PARAM_CLOSE.chars().nth(buf.len());
                if expect == Some(ch) {
                    buf.push(ch);
                    if buf.len() == PARAM_CLOSE.len() {
                        self.close_done = true;
                    }
                    return;
                }
                // candidate broke: the buffered chars are value text
                let b = self.close_buf.take().unwrap();
                self.close_done = false;
                self.line_start = false;
                for c in b.chars() {
                    self.value_char(c);
                }
            } else {
                if ch == '\n' {
                    self.close_buf = None;
                    self.close_done = false;
                    self.finish_param();
                    return;
                }
                if ch.is_whitespace() {
                    // trailing whitespace on the candidate line: kept in the
                    // buffer so a break restores the original char order
                    buf.push(ch);
                    return;
                }
                // trailing text after the tag: the line is value text
                let b = self.close_buf.take().unwrap();
                self.close_done = false;
                self.line_start = false;
                for c in b.chars() {
                    self.value_char(c);
                }
            }
        } else if self.line_start && ch == '<' {
            self.close_buf = Some("<".to_string());
            return;
        }
        self.value_char(ch);
    }

    fn value_char(&mut self, ch: char) {
        if ch == '\n' {
            if self.mode.is_none() && !self.word.is_empty() {
                self.decide_word();
            }
            self.pending_ws.push('\n');
            self.line_start = true;
            return;
        }
        if self.mode.is_none() {
            if ch.is_whitespace() {
                // the whitespace that ends a undecided first word is released
                // AFTER the word itself, so decide before buffering it
                if !self.word.is_empty() {
                    self.decide_word();
                }
                self.pending_ws.push(ch);
                return;
            }
            if !self.word.is_empty() {
                self.word.push(ch);
                return;
            }
            if is_json_start(ch) {
                self.emit_prefix();
                self.mode = Some(Mode::Json);
                self.pending_ws.clear(); // a JSON value is trimmed
                self.emit_args(&ch.to_string());
                self.line_start = false;
                return;
            }
            if matches!(ch, 't' | 'f' | 'n') {
                self.word.push(ch);
                return;
            }
            self.emit_prefix();
            self.mode = Some(Mode::Str);
            let ws = std::mem::take(&mut self.pending_ws);
            self.emit_args("\"");
            self.emit_args(&json_escape(&ws));
            self.emit_args(&json_escape(&ch.to_string()));
            self.line_start = false;
            return;
        }
        // mode decided
        if ch.is_whitespace() {
            self.pending_ws.push(ch);
            return;
        }
        let ws = std::mem::take(&mut self.pending_ws);
        if self.mode == Some(Mode::Str) {
            if !ws.is_empty() {
                self.emit_args(&json_escape(&ws));
            }
            self.emit_args(&json_escape(&ch.to_string()));
        } else {
            if !ws.is_empty() {
                self.emit_args(&ws);
            }
            self.emit_args(&ch.to_string());
        }
        self.line_start = false;
    }

    fn finish_param(&mut self) {
        if self.mode.is_none() && !self.word.is_empty() {
            self.decide_word();
        }
        match self.mode {
            None => {
                // whitespace-only value: the raw text is the string; the
                // final newline and the close tag's indent are dropped
                let cut = self.pending_ws.rfind('\n').unwrap_or(self.pending_ws.len());
                self.emit_prefix();
                self.emit_args("\"");
                self.emit_args(&json_escape(&self.pending_ws[..cut]));
                self.emit_args("\"");
            }
            Some(Mode::Str) => {
                let cut = self.pending_ws.rfind('\n').unwrap_or(self.pending_ws.len());
                if cut > 0 {
                    self.emit_args(&json_escape(&self.pending_ws[..cut]));
                }
                self.emit_args("\"");
            }
            Some(Mode::Json) => {
                // trailing whitespace of a JSON value is trimmed away
            }
        }
        self.nparams += 1;
        self.pending_ws.clear();
        self.mode = None;
        self.word.clear();
        self.state = PState::Params;
        self.line_start = true;
    }

    fn decide_word(&mut self) {
        let w = std::mem::take(&mut self.word);
        if matches!(w.as_str(), "true" | "false" | "null") {
            self.emit_prefix();
            self.mode = Some(Mode::Json);
            self.pending_ws.clear();
            self.emit_args(&w);
        } else {
            self.emit_prefix();
            self.mode = Some(Mode::Str);
            let ws = std::mem::take(&mut self.pending_ws);
            self.emit_args("\"");
            self.emit_args(&json_escape(&ws));
            self.emit_args(&json_escape(&w));
        }
    }

    fn emit_args(&mut self, s: &str) {
        if !s.is_empty() {
            self.frag.push_str(s);
        }
    }

    fn flush_frag(&mut self) {
        if !self.frag.is_empty() {
            let f = std::mem::take(&mut self.frag);
            self.events.push(CallEvent::Args { fragment: f });
        }
    }

    fn emit_start(&mut self, name: String) {
        self.flush_frag();
        self.events.push(CallEvent::Start { name });
    }

    fn emit_prefix(&mut self) {
        let sep = if self.nparams > 0 { ", " } else { "" };
        self.emit_args(&format!("{sep}\"{}\": ", json_escape(&self.key)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn single_call_with_two_parameters() {
        let body = "\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n";
        let c = parse_call_body(body).expect("parse");
        assert_eq!(c.name, "get_weather");
        assert_eq!(c.arguments, json!({"city": "Paris", "days": 3}));
    }

    #[test]
    fn object_and_array_values_and_multiline_strings() {
        let body = "<function=search>\n<parameter=q>\nparis 75001\n</parameter>\n<parameter=opts>\n{\"a\": [1, 2]}\n</parameter>\n<parameter=note>\nline one\nline two\n</parameter>\n</function>";
        let c = parse_call_body(body).expect("parse");
        assert_eq!(c.name, "search");
        assert_eq!(
            c.arguments,
            json!({"q": "paris 75001", "opts": {"a": [1, 2]}, "note": "line one\nline two"})
        );
    }

    #[test]
    fn quoted_string_values_stay_strings() {
        let body = "<function=f>\n<parameter=s>\n\"hello\"\n</parameter>\n</function>";
        let c = parse_call_body(body).expect("parse");
        assert_eq!(c.arguments, json!({"s": "hello"}));
    }

    #[test]
    fn no_parameters_yields_empty_object() {
        let c = parse_call_body("<function=get_time>\n</function>").expect("parse");
        assert_eq!(c.name, "get_time");
        assert_eq!(c.arguments, json!({}));
    }

    #[test]
    fn crlf_input_is_tolerated() {
        let body = "<function=f>\r\n<parameter=k>\r\nv\r\n</parameter>\r\n</function>";
        let c = parse_call_body(body).expect("parse");
        assert_eq!(c.name, "f");
        assert_eq!(c.arguments, json!({"k": "v"}));
    }

    #[test]
    fn missing_function_header_is_none() {
        assert!(parse_call_body("<parameter=k>\nv\n</parameter>").is_none());
        assert!(parse_call_body("").is_none());
        assert!(parse_call_body("\n\n").is_none());
    }

    #[test]
    fn empty_name_is_none() {
        assert!(parse_call_body("<function=>\n</function>").is_none());
    }

    #[test]
    fn truncated_body_without_close_still_parses() {
        // max_tokens cut the body before </function>: whatever parameters
        // closed cleanly are kept
        let c = parse_call_body("<function=f>\n<parameter=a>\n1\n</parameter>\n<parameter=b")
            .expect("parse");
        assert_eq!(c.name, "f");
        assert_eq!(c.arguments, json!({"a": 1}));
    }

    #[test]
    fn stray_text_between_parameters_is_ignored() {
        let body = "<function=f>\nnoise\n<parameter=a>\n1\n</parameter>\n</function>";
        let c = parse_call_body(body).expect("parse");
        assert_eq!(c.arguments, json!({"a": 1}));
    }

    #[test]
    fn duplicate_keys_keep_the_last_value() {
        let body = "<function=f>\n<parameter=a>\n1\n</parameter>\n<parameter=a>\n2\n</parameter>\n</function>";
        let c = parse_call_body(body).expect("parse");
        assert_eq!(c.arguments, json!({"a": 2}));
    }

    // ---- StreamCallParser ----------------------------------------------------------

    /// Feed `body` through the streaming parser in pieces of `chunk` chars
    /// and close it like TOOL_CALL_C would.
    fn run(body: &str, chunk: usize) -> Vec<CallEvent> {
        let mut p = StreamCallParser::new();
        p.begin();
        let chars: Vec<char> = body.chars().collect();
        for piece in chars.chunks(chunk.max(1)) {
            let s: String = piece.iter().collect();
            p.feed(&s);
        }
        p.close();
        p.take_events()
    }

    fn names(events: &[CallEvent]) -> Vec<&str> {
        events
            .iter()
            .filter_map(|e| match e {
                CallEvent::Start { name } => Some(name.as_str()),
                _ => None,
            })
            .collect()
    }

    fn args_concat(events: &[CallEvent]) -> String {
        let mut out = String::new();
        for e in events {
            if let CallEvent::Args { fragment } = e {
                out += fragment;
            }
        }
        out
    }

    #[test]
    fn streaming_concat_matches_parser_on_all_bodies() {
        let bodies = [
            "\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n",
            "<function=search>\n<parameter=q>\nparis 75001\n</parameter>\n<parameter=opts>\n{\"a\": [1, 2]}\n</parameter>\n<parameter=note>\nline one\nline two\n</parameter>\n</function>",
            "<function=f>\n<parameter=s>\n\"hello\"\n</parameter>\n</function>",
            "<function=get_time>\n</function>",
            "<function=f>\nnoise\n<parameter=a>\n1\n</parameter>\n</function>",
            "<parameter=k>\nv\n</parameter>",
            "",
            "\n\n",
        ];
        for body in bodies {
            for chunk in [1usize, 3, 7, 100] {
                let ev = run(body, chunk);
                match parse_call_body(body) {
                    Some(c) => {
                        assert_eq!(names(&ev), vec![c.name.as_str()], "body: {body}");
                        let got: Value =
                            serde_json::from_str(&args_concat(&ev)).expect("valid json");
                        assert_eq!(got, c.arguments, "body: {body} chunk: {chunk}");
                    }
                    None => assert!(ev.is_empty(), "body: {body} chunk: {chunk}"),
                }
            }
        }
    }

    #[test]
    fn streaming_escapes_string_values_with_quotes_newlines_and_unicode() {
        let body = "<function=f>\n<parameter=s>\nsay \"hi\"\nüber\n</parameter>\n</function>";
        let ev = run(body, 2);
        let got: Value = serde_json::from_str(&args_concat(&ev)).expect("valid json");
        assert_eq!(got, json!({"s": "say \"hi\"\nüber"}));
    }

    #[test]
    fn boolean_and_null_literals_stream_as_json() {
        let body = "<function=f>\n<parameter=a>\ntrue\n</parameter>\n<parameter=b>\nnull\n</parameter>\n<parameter=c>\nnullish concept\n</parameter>\n</function>";
        let ev = run(body, 1);
        let got: Value = serde_json::from_str(&args_concat(&ev)).expect("valid json");
        assert_eq!(got, json!({"a": true, "b": null, "c": "nullish concept"}));
    }

    #[test]
    fn whitespace_only_value_is_a_string() {
        let body = "<function=f>\n<parameter=k>\n   \n</parameter>\n</function>";
        let ev = run(body, 1);
        let got: Value = serde_json::from_str(&args_concat(&ev)).expect("valid json");
        assert_eq!(got, parse_call_body(body).unwrap().arguments);
    }

    #[test]
    fn two_calls_in_one_stream() {
        let mut p = StreamCallParser::new();
        p.begin();
        p.feed("<function=a>\n<parameter=x>\n1\n</parameter>\n</function>\n");
        p.close();
        p.begin();
        p.feed("<function=b>\n<parameter=y>\n\"two\"\n</parameter>\n</function>");
        p.close();
        let ev = p.take_events();
        assert_eq!(names(&ev), vec!["a", "b"]);
        // per-call concat: split at the second Start
        let mut concats = [String::new(), String::new()];
        let mut i = 0;
        for e in &ev {
            match e {
                CallEvent::Start { .. } => i += 1,
                CallEvent::Args { fragment } => concats[i - 1] += fragment,
            }
        }
        assert_eq!(
            serde_json::from_str::<Value>(&concats[0]).unwrap(),
            json!({"x": 1})
        );
        assert_eq!(
            serde_json::from_str::<Value>(&concats[1]).unwrap(),
            json!({"y": "two"})
        );
    }

    #[test]
    fn abort_between_parameters_yields_valid_partial_json() {
        let mut p = StreamCallParser::new();
        p.begin();
        p.feed("<function=f>\n<parameter=a>\n1\n</parameter>\n<parameter=b>\n");
        p.abort();
        let ev = p.take_events();
        let got: Value = serde_json::from_str(&args_concat(&ev)).expect("valid json");
        assert_eq!(got, json!({"a": 1}));
    }

    #[test]
    fn abort_mid_string_value_closes_the_quote_and_object() {
        let mut p = StreamCallParser::new();
        p.begin();
        p.feed("<function=f>\n<parameter=a>\n1\n</parameter>\n<parameter=s>\nhello wor");
        p.abort();
        let ev = p.take_events();
        let got: Value = serde_json::from_str(&args_concat(&ev)).expect("valid json");
        assert_eq!(got, json!({"a": 1, "s": "hello wor"}));
    }

    #[test]
    fn abort_mid_json_value_is_left_unparseable() {
        // a partial raw JSON value cannot be repaired; clients discard the
        // call when finish_reason is not "tool_calls"
        let mut p = StreamCallParser::new();
        p.begin();
        p.feed("<function=f>\n<parameter=o>\n{\"a\": [1,");
        p.abort();
        let ev = p.take_events();
        assert!(serde_json::from_str::<Value>(&args_concat(&ev)).is_err());
    }

    #[test]
    fn abort_before_any_parameter_closes_the_empty_object() {
        let mut p = StreamCallParser::new();
        p.begin();
        p.feed("<function=f>\n");
        p.abort();
        let ev = p.take_events();
        assert_eq!(names(&ev), vec!["f"]);
        // only the object opener was streamed; abort closes it -> {}
        assert_eq!(args_concat(&ev), "{}");
    }

    #[test]
    fn close_tag_with_stray_trailing_text_is_value_content() {
        // a line like `</parameter> x` is NOT the terminator (parse_call_body
        // agreement): the buffered candidate must come back as value text
        let body = "<function=f>\n<parameter=k>\n</parameter> x\n</function>";
        let ev = run(body, 1);
        let got: Value = serde_json::from_str(&args_concat(&ev)).expect("valid json");
        assert_eq!(got, parse_call_body(body).unwrap().arguments);
    }
}
