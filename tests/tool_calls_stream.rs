//! Tool-call parsing on the real tokenizer: the wire format `build_segments`
//! renders for assistant `tool_calls` must parse back out of an
//! `AnswerStream` into the same calls, and the parsed calls must re-render
//! byte-identically (the multi-turn round trip).
//!
//! Skipped when the model artifact is absent.

use std::path::Path;

use serde_json::{json, Value};

use inferram::gguf::GgufFile;
use inferram::template::{self, ChatOpts, Message, TOOL_CALL_C, TOOL_CALL_O};
use inferram::tokenizer::Tokenizer;
use inferram::toolcall::CallEvent;

const TRUNK: &str = "/media/dennis/storage/Models/LLMs/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf";

fn tok() -> Option<Tokenizer> {
    let p = std::env::var("INFERRAM_GGUF").unwrap_or_else(|_| TRUNK.to_string());
    if !Path::new(&p).exists() {
        eprintln!("skipping: {} not present", p);
        return None;
    }
    let g = GgufFile::open(Path::new(&p)).expect("open trunk");
    Some(Tokenizer::from_gguf(&g).expect("tokenizer"))
}

/// The golden `tool_round` assistant turn (transcribed from
/// tests/tokenizer_golden.rs): reasoning + two calls, one with an object
/// argument.
fn assistant_turn() -> Value {
    json!({
        "role": "assistant",
        "content": "",
        "reasoning_content": "I should call the tool.",
        "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Paris", "days": 3}}},
            {"id": "c2", "type": "function", "function": {"name": "search", "arguments": {"q": "paris 75001", "opts": {"a": [1, 2]}}}}
        ]
    })
}

fn no_prompt_opts() -> ChatOpts {
    ChatOpts {
        add_generation_prompt: false,
        ..Default::default()
    }
}

/// Encode just the assistant turn (the leading effort system turn is prompt
/// scaffolding, not something the model generates).
fn assistant_turn_ids(tok: &Tokenizer, msg: &Value) -> Vec<u32> {
    let m = Message::from_value(msg).expect("parse message");
    let segs = template::build_segments(&[m], None, &no_prompt_opts()).expect("segments");
    // the model generates everything after the turn header (IM_START +
    // "assistant\n" is prompt scaffolding); the first generated segment is
    // the think open tag
    let start = segs
        .iter()
        .position(|s| s.text == format!("{}assistant\n", template::IM_START))
        .expect("assistant turn in segments")
        + 1;
    // generation stops at im_end; the turn's trailing scaffolding after it is
    // never generated
    let end = segs[start..]
        .iter()
        .position(|s| s.text == template::IM_END)
        .map(|p| start + p)
        .unwrap_or(segs.len());
    template::to_tokens(&segs[start..end], tok).expect("encode")
}

#[test]
fn tool_tags_are_single_special_tokens() {
    // AnswerStream intercepts the tags at token level; that only works if
    // each literal is exactly one vocab entry
    let Some(tok) = tok() else { return };
    let o = tok
        .token_id(TOOL_CALL_O)
        .expect("tool-call open tag in vocab");
    let c = tok
        .token_id(TOOL_CALL_C)
        .expect("tool-call close tag in vocab");
    assert_eq!(o, 248058, "open tag id");
    assert_eq!(c, 248059, "close tag id");
    assert!(tok.is_special(o) && tok.is_special(c));
    // and encoding the literals with allow_special yields the single tokens
    assert_eq!(tok.encode(TOOL_CALL_O, true).unwrap(), vec![o]);
    assert_eq!(tok.encode(TOOL_CALL_C, true).unwrap(), vec![c]);
}

#[test]
fn streamed_tool_calls_parse() {
    let Some(tok) = tok() else { return };
    let msg = assistant_turn();
    let ids = assistant_turn_ids(&tok, &msg);
    let o = tok.token_id(TOOL_CALL_O).unwrap();
    assert!(
        ids.contains(&o),
        "the rendered turn must contain the open tag"
    );

    let mut ans = template::AnswerStream::new(&tok, true);
    let mut events = Vec::new();
    for &id in &ids {
        ans.push(id);
        events.extend(ans.take_events());
    }
    ans.finish();
    events.extend(ans.take_events());

    assert_eq!(ans.reasoning(), "I should call the tool.");
    // the call bodies never leak into the answer text
    assert_eq!(ans.content(), "");
    assert!(!ans.in_tool(), "both calls closed");

    let calls = ans.take_calls();
    assert_eq!(calls.len(), 2, "both calls parsed");
    assert_eq!(calls[0].name, "get_weather");
    assert_eq!(calls[0].arguments, json!({"city": "Paris", "days": 3}));
    assert_eq!(calls[1].name, "search");
    assert_eq!(
        calls[1].arguments,
        json!({"q": "paris 75001", "opts": {"a": [1, 2]}})
    );
    // draining empties the queue
    assert!(ans.take_calls().is_empty());

    // incremental streaming: one Start per call, and each call's argument
    // fragments concatenate to JSON that parses to the fixture arguments
    let names: Vec<&str> = events
        .iter()
        .filter_map(|e| match e {
            CallEvent::Start { name } => Some(name.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(names, vec!["get_weather", "search"]);
    let mut concats = [String::new(), String::new()];
    let mut idx = 0;
    for e in &events {
        match e {
            CallEvent::Start { .. } => idx += 1,
            CallEvent::Args { fragment } => {
                concats[idx - 1] += fragment;
            }
        }
    }
    assert_eq!(
        serde_json::from_str::<Value>(&concats[0]).expect("call 0 json"),
        json!({"city": "Paris", "days": 3})
    );
    assert_eq!(
        serde_json::from_str::<Value>(&concats[1]).expect("call 1 json"),
        json!({"q": "paris 75001", "opts": {"a": [1, 2]}})
    );
}

#[test]
fn round_trip_renders_identically() {
    // parse(render(x)) must re-render byte-identically, or a multi-turn
    // conversation drifts every time the client echoes the assistant turn
    let Some(tok) = tok() else { return };
    let msg = assistant_turn();
    let m = Message::from_value(&msg).expect("parse message");
    let segs_orig = template::build_segments(&[m], None, &no_prompt_opts()).expect("segments");

    let ids = assistant_turn_ids(&tok, &msg);
    let mut ans = template::AnswerStream::new(&tok, true);
    for &id in &ids {
        ans.push(id);
    }
    let calls = ans.take_calls();
    assert_eq!(calls.len(), 2);

    // rebuild an assistant message from the parsed calls (fresh ids: ids are
    // never rendered into prompts, only used to pair tool results)
    let tool_calls: Vec<Value> = calls
        .iter()
        .enumerate()
        .map(|(i, c)| {
            json!({
                "id": format!("rt{}", i),
                "type": "function",
                "function": {"name": c.name, "arguments": c.arguments}
            })
        })
        .collect();
    let msg2 = json!({
        "role": "assistant",
        "content": "",
        "reasoning_content": "I should call the tool.",
        "tool_calls": tool_calls
    });
    let m2 = Message::from_value(&msg2).expect("parse rebuilt message");
    let segs_rt = template::build_segments(&[m2], None, &no_prompt_opts()).expect("segments");

    assert_eq!(
        template::render_string(&segs_orig),
        template::render_string(&segs_rt),
        "round trip changed the rendered turn"
    );
    // and token-for-token, which is what actually matters for the next prefill
    let t1 = template::to_tokens(&segs_orig, &tok).unwrap();
    let t2 = template::to_tokens(&segs_rt, &tok).unwrap();
    assert_eq!(t1, t2);
}

#[test]
fn truncated_call_is_dropped() {
    // generation cut mid-body: the open tag was seen but never closed, so no
    // call may surface and nothing may leak into the text
    let Some(tok) = tok() else { return };
    let mut ids = vec![tok.token_id(TOOL_CALL_O).unwrap()];
    ids.extend(
        tok.encode("<function=get_weather>\n<parameter=city>\nPa", true)
            .unwrap(),
    );

    let mut ans = template::AnswerStream::new(&tok, false);
    for &id in &ids {
        ans.push(id);
    }
    ans.finish();
    assert!(ans.in_tool(), "still inside the open call");
    assert!(ans.take_calls().is_empty(), "truncated call must not parse");
    assert_eq!(ans.content(), "");
    assert_eq!(ans.reasoning(), "");
}
