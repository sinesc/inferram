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
}
