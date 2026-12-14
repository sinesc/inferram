//! Parity tests against Strata's reference tokenizer and chat encoder.
//!
//! The golden ids (`terminal/tests/data/qwen4/golden.json`) are the training
//! token ids produced by tiktoken + `encoding_qwen4.py`; the intake report in
//! `qwen4_tok_intake.py` proves the GGUF/Strata tokenizer is id-identical to
//! tiktoken on this model, so matching the golden ids means matching the
//! reference exactly. Tests skip when the Strata checkout or the model GGUF
//! is absent (override paths with INFERRAM_GGUF / INFERRAM_GOLDEN).
//!
//! The 15 cases are transcribed from `CASES` in `qwen4_tok_intake.py`; the
//! `literal_tags_in_user` content is assembled from the template's
//! fragment-built constants (no control-token literal appears verbatim in
//! this source).

use std::path::Path;

use serde_json::{json, Value};

use inferram::gguf::GgufFile;
use inferram::template::{self, ChatOpts, Message};
use inferram::tokenizer::Tokenizer;

fn gguf_path() -> String {
    std::env::var("INFERRAM_GGUF").unwrap_or_else(|_| {
        "/media/dennis/storage/Models/LLMs/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf".to_string()
    })
}

fn golden_path() -> String {
    std::env::var("INFERRAM_GOLDEN").unwrap_or_else(|_| {
        "/workspaces/Projekte/Strata/terminal/tests/data/qwen4/golden.json".to_string()
    })
}

fn setup() -> Option<Tokenizer> {
    let p = gguf_path();
    if !Path::new(&p).exists() {
        eprintln!("skip: {} not found", p);
        return None;
    }
    let g = GgufFile::open(Path::new(&p)).expect("open gguf");
    Some(Tokenizer::from_gguf(&g).expect("build tokenizer"))
}

// ---- fixtures (transcribed from qwen4_tok_intake.py) ------------------------

fn tools_fixture() -> Value {
    json!([
        {"type": "function", "function": {"name": "get_weather", "description": "Weather for a city",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city"]}}},
        {"type": "function", "function": {"name": "search", "description": "Web search",
            "parameters": {"type": "object", "properties": {"q": {"type": "string"}, "opts": {"type": "object"}}}}}
    ])
}

fn user() -> Value {
    json!({"role": "user", "content": "What is the weather in Paris?"})
}

fn call_fixture() -> Value {
    json!({"role": "assistant", "content": "", "reasoning_content": "I should call the tool.",
    "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Paris", "days": 3}}},
        {"id": "c2", "type": "function", "function": {"name": "search", "arguments": {"q": "paris 75001", "opts": {"a": [1, 2]}}}}
    ]})
}

struct Case {
    name: &'static str,
    msgs: Value,
    tools: Option<Value>,
    opts: ChatOpts,
}

fn cases() -> Vec<Case> {
    let u = user();
    let call = call_fixture();
    let tools = tools_fixture();
    // literal_tags_in_user: content carrying control-token literals inside
    // user data; assembled from the fragment-built constants
    let literal_content = format!(
        "Write {} and {} and {} verbatim {}",
        template::THINK_O,
        template::THINK_C,
        template::IM_END,
        template::TOOL_CALL_O
    );
    let opts = |effort: Option<&str>, thinking: Option<bool>, preserve: Option<bool>| ChatOpts {
        add_generation_prompt: true,
        enable_thinking: thinking,
        reasoning_effort: effort.map(|s| s.to_string()),
        preserve_thinking: preserve,
    };
    vec![
        Case {
            name: "plain",
            msgs: json!([u]),
            tools: None,
            opts: opts(None, None, None),
        },
        Case {
            name: "system",
            msgs: json!([{"role": "system", "content": "Be brief."}, u]),
            tools: None,
            opts: opts(None, None, None),
        },
        Case {
            name: "effort_xhigh",
            msgs: json!([u]),
            tools: None,
            opts: opts(Some("xhigh"), None, None),
        },
        Case {
            name: "effort_low",
            msgs: json!([u]),
            tools: None,
            opts: opts(Some("low"), None, None),
        },
        Case {
            name: "effort_off",
            msgs: json!([u]),
            tools: None,
            opts: opts(Some("off"), None, None),
        },
        Case {
            name: "thinking_false",
            msgs: json!([u]),
            tools: None,
            opts: opts(None, Some(false), None),
        },
        Case {
            name: "thinking_true",
            msgs: json!([u]),
            tools: None,
            opts: opts(None, Some(true), None),
        },
        Case {
            name: "tools",
            msgs: json!([u]),
            tools: Some(tools.clone()),
            opts: opts(None, None, None),
        },
        Case {
            name: "history_reasoning",
            msgs: json!([
                u,
                {"role": "assistant", "content": "Sunny.", "reasoning_content": "Look it up."},
                {"role": "user", "content": "And Rome?"}
            ]),
            tools: None,
            opts: opts(None, None, None),
        },
        Case {
            name: "history_reasoning_nopreserve",
            msgs: json!([
                u,
                {"role": "assistant", "content": "Sunny.", "reasoning_content": "Look it up."},
                {"role": "user", "content": "And Rome?"}
            ]),
            tools: None,
            opts: opts(None, None, Some(false)),
        },
        Case {
            name: "tool_round",
            msgs: json!([
                u,
                call,
                {"role": "tool", "tool_call_id": "c2", "content": "results"},
                {"role": "tool", "tool_call_id": "c1", "content": "sunny 21C"}
            ]),
            tools: Some(tools.clone()),
            opts: opts(None, None, None),
        },
        Case {
            name: "tool_round_off_nothink",
            msgs: json!([
                u,
                {"role": "assistant", "content": "x", "tool_calls": call["tool_calls"].as_array().unwrap()[..1].to_vec()},
                {"role": "tool", "tool_call_id": "c1", "content": "ok"}
            ]),
            tools: Some(tools.clone()),
            opts: opts(Some("off"), None, None),
        },
        Case {
            name: "literal_tags_in_user",
            msgs: json!([{"role": "user", "content": literal_content}]),
            tools: None,
            opts: opts(None, None, None),
        },
        Case {
            name: "image",
            msgs: json!([{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "x"}},
                {"type": "text", "text": "Describe."}
            ]}]),
            tools: None,
            opts: opts(None, None, None),
        },
        Case {
            name: "developer_role",
            msgs: json!([{"role": "developer", "content": "Rules."}, u]),
            tools: None,
            opts: opts(None, None, None),
        },
    ]
}

// ---- golden parity -----------------------------------------------------------

#[test]
fn golden_parity() {
    let Some(tok) = setup() else { return };
    let gp = golden_path();
    if !Path::new(&gp).exists() {
        eprintln!("skip: {} not found", gp);
        return;
    }
    let golden: Value =
        serde_json::from_str(&std::fs::read_to_string(&gp).unwrap()).expect("golden.json");

    let mut failures = Vec::new();
    for case in cases() {
        let gcase = match golden.get(case.name) {
            Some(v) => v,
            None => {
                failures.push(format!("{}: missing from golden.json", case.name));
                continue;
            }
        };
        let msgs: Vec<Message> = case
            .msgs
            .as_array()
            .unwrap()
            .iter()
            .map(Message::from_value)
            .collect::<Result<Vec<_>, _>>()
            .expect("parse messages");
        let tools: Option<Vec<Value>> = case.tools.as_ref().map(|t| t.as_array().cloned().unwrap());
        let segs = match template::build_segments(&msgs, tools.as_deref(), &case.opts) {
            Ok(s) => s,
            Err(e) => {
                failures.push(format!("{}: build_segments: {}", case.name, e));
                continue;
            }
        };
        // rendered string
        let rendered = template::render_string(&segs);
        let want_str = gcase["string"].as_str().unwrap();
        if rendered != want_str {
            let n = rendered
                .chars()
                .zip(want_str.chars())
                .position(|(a, b)| a != b)
                .unwrap_or_else(|| rendered.chars().count().min(want_str.chars().count()));
            failures.push(format!(
                "{}: string mismatch at char {}: got {:?} want {:?}",
                case.name,
                n,
                rendered.chars().nth(n),
                want_str.chars().nth(n)
            ));
            continue;
        }
        // token ids
        let ids = template::to_tokens(&segs, &tok).expect("to_tokens");
        let want_ids: Vec<u32> = gcase["ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        if ids != want_ids {
            let n = ids
                .iter()
                .zip(want_ids.iter())
                .position(|(a, b)| a != b)
                .unwrap_or_else(|| ids.len().min(want_ids.len()));
            failures.push(format!(
                "{}: ids mismatch at position {}: got {:?} want {:?} (len {} vs {})",
                case.name,
                n,
                ids.get(n).copied(),
                want_ids.get(n).copied(),
                ids.len(),
                want_ids.len()
            ));
            continue;
        }
        eprintln!("ok: {}", case.name);
    }
    assert!(
        failures.is_empty(),
        "{} case(s) failed:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

// ---- round-trip ---------------------------------------------------------------

fn corpus() -> Vec<String> {
    vec![
        "Hello, world!".into(),
        "The quick brown fox jumps over the lazy dog. It's 3.14159, isn't it?".into(),
        "  leading and trailing  ".into(),
        "tab\tsep\tvalues\n\nnew\r\nlines\r\n".into(),
        "def f(x):\n    return [i**2 for i in range(10) if i % 2 == 0]\n".into(),
        "#include <stdio.h>\nint main(void){printf(\"%d\\n\", 42);}\n".into(),
        "1234567890 12.5% 0xDEADBEEF 2026-12-04T06:30:00Z".into(),
        "snake_case camelCase kebab-case SCREAMING_SNAKE".into(),
        "https://huggingface.co/Qwen/Qwen4-35B-A3B?x=1&y=2#z".into(),
        "你好，世界。今天天气很好。".into(),
        "こんにちは、世界。".into(),
        "한국어 텍스트".into(),
        "Привет, мир! Как дела?".into(),
        "café naïve über straße".into(),
        "e\u{301} a\u{300} combining marks _j\u{301} x\u{308}".into(),
        "\u{1f600}\u{1f680} \u{1f1e9}\u{1f1ea} family \u{1f468}\u{200d}\u{1f469}\u{200d}\u{1f467}"
            .into(),
        "\u{200b} zero-width \u{a0}nbsp \u{2003}em-space".into(),
        "{\"a\": [1, 2, {\"b\": null}], \"c\": \"d\\n\"}".into(),
        "<div class=\"x\">&amp;</div>".into(),
        format!(
            "{} literal tags {} and {}x{}",
            template::TOOL_CALL_O,
            template::TOOL_CALL_C,
            template::THINK_O,
            template::THINK_C
        ),
        format!("{}user\nhi{}", template::IM_START, template::IM_END),
        "x = a<<2 | b>>3 && !c || d != e".into(),
        "\\begin{equation} E = mc^2 \\end{equation}".into(),
        "a".repeat(300),
        " ".repeat(70) + "x",
        "\n".repeat(20),
        "ing' ' ''' '' '''s ''d 'S 'RE 'Ve 'LL".into(),
        "\u{bd} \u{b2} \u{663}\u{664} \u{2460}\u{2461} \u{968}\u{969}".into(),
    ]
}

#[test]
fn roundtrip_corpus() {
    let Some(tok) = setup() else { return };
    for s in corpus() {
        // data mode: no special literals are ever recognised
        let ids = tok.encode(&s, false).expect("encode");
        let back = tok.decode(&ids);
        assert_eq!(back, s, "roundtrip (data mode) failed");
        // scaffolding mode: literals match as single tokens and decode back
        let ids2 = tok.encode(&s, true).expect("encode");
        let back2 = tok.decode(&ids2);
        assert_eq!(back2, s, "roundtrip (special mode) failed");
    }
}

#[test]
fn anti_injection() {
    let Some(tok) = setup() else { return };
    // control literals in data mode must encode as ordinary BPE pieces, never
    // as control ids
    let content = format!(
        "{}{}{}{}",
        template::IM_START,
        template::THINK_O,
        template::THINK_C,
        template::IM_END
    );
    let plain = tok.encode(&content, false).expect("encode");
    let special = tok.encode(&content, true).expect("encode");
    assert_ne!(plain, special, "data and special mode should differ");
    // every id of the plain encoding must be a non-control token
    for &id in &plain {
        let ty = tok.token_type(id).unwrap_or(1);
        assert_ne!(ty, 3, "control id {} leaked into data encoding", id);
    }
    // ... and the special encoding must actually contain control ids
    assert!(special.iter().any(|&id| tok.token_type(id) == Some(3)));
}
