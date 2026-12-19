//! Golden parity regression: compares `inferram generate` greedy output
//! against the frozen reference sequences in tests/parity_golden.txt.
//!
//! The goldens were captured from the Strata reference binary when all three
//! cases first matched token-for-token. They are the parity standard because
//! Strata's adaptive expert cache is not bit-exact run to run (see the golden
//! file header). Skips when the model artifacts are absent.

use std::path::Path;
use std::process::Command;

const TRUNK: &str = "/media/dennis/storage/Models/LLMs/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf";
const ENGRAM: &str = "/media/dennis/storage/Models/LLMs/!shared/Qwen4-35B-A3B-engram-Q8_0.gguf";

struct Case {
    name: String,
    ids: String,
    expected: Vec<u32>,
}

fn goldens() -> Vec<Case> {
    let path = std::env::var("INFERRAM_GOLDEN")
        .unwrap_or_else(|_| format!("{}/tests/parity_golden.txt", env!("CARGO_MANIFEST_DIR")));
    let text = std::fs::read_to_string(&path).expect("golden file readable");
    let mut cases = Vec::new();
    for line in text.lines() {
        let line = line.trim_end();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut fields = line.split('\t');
        let name = fields.next().expect("name").to_string();
        let ids = fields.next().expect("ids").to_string();
        let expected: Vec<u32> = fields
            .next()
            .expect("expected")
            .split_whitespace()
            .map(|s| s.parse().expect("id parses"))
            .collect();
        assert!(fields.next().is_none(), "trailing junk in golden line");
        cases.push(Case {
            name,
            ids,
            expected,
        });
    }
    cases
}

#[test]
fn greedy_matches_golden() {
    let trunk = std::env::var("INFERRAM_GGUF").unwrap_or_else(|_| TRUNK.to_string());
    let engram = std::env::var("INFERRAM_ENGRAM").unwrap_or_else(|_| ENGRAM.to_string());
    if !Path::new(&trunk).exists() || !Path::new(&engram).exists() {
        eprintln!("SKIP: model artifacts not present");
        return;
    }
    let bin = env!("CARGO_BIN_EXE_inferram");
    let mut cases = goldens();
    assert!(!cases.is_empty(), "no golden cases parsed");
    // long-context cases (prompt > 4096 tokens) run ~80 min at prototype
    // prefill speeds; opt-in via INFERRAM_INCLUDE_LONG=1 (user test budget ~5 min)
    if std::env::var("INFERRAM_INCLUDE_LONG").ok().as_deref() != Some("1") {
        cases.retain(|c| c.ids.split(',').count() <= 4096);
        assert!(!cases.is_empty(), "no short golden cases parsed");
    }

    for case in &cases {
        // ctx must fit prompt + generation headroom (same sizing as
        // dev/scripts/parity.sh); the default 16384 does not fit the 16k case
        let n_prompt = case.ids.split(',').count();
        let ctx = (n_prompt + case.expected.len() + 16).to_string();
        let out = Command::new(bin)
            .args([
                "generate",
                "--weights",
                &trunk,
                "--engram",
                &engram,
                "--tokens",
                &case.ids,
                "--max-tokens",
                &case.expected.len().to_string(),
                "--temp",
                "0",
                "--ctx",
                &ctx,
            ])
            .output()
            .expect("binary runs");
        assert!(
            out.status.success(),
            "case {}: generate failed: {}",
            case.name,
            String::from_utf8_lossy(&out.stderr)
        );
        let stdout = String::from_utf8_lossy(&out.stdout);
        let ids_line = stdout
            .lines()
            .find(|l| l.starts_with("ids: ["))
            .unwrap_or_else(|| panic!("case {}: no ids line in {}", case.name, stdout));
        let inner = ids_line.trim_start_matches("ids: [").trim_end_matches(']');
        let got: Vec<u32> = inner
            .split(',')
            .filter(|s| !s.trim().is_empty())
            .map(|s| s.trim().parse().expect("id parses"))
            .collect();
        assert_eq!(
            got, case.expected,
            "case {} diverged from golden",
            case.name
        );
        eprintln!("case {} PASS", case.name);
    }
}
