//! Streaming decode + stop handling, on the real tokenizer.
//!
//! Regression cover for the "model cannot stop" report:
//! - a completion whose text contains a multi-byte character that BPE splits
//!   across two tokens must stream as whole characters (no ) and must never
//!   re-send text it already sent (that re-send is what made the web UI look
//!   like an endless loop);
//! - the think tags route reasoning to its own field instead of the answer;
//! - im_end is samplable (it is the stop signal) and contributes no text.
//!
//! Skipped when the model artifact is absent.

use std::path::Path;

use inferram::gguf::GgufFile;
use inferram::sampler::{sample_step, SplitMix64};
use inferram::template::{AnswerStream, IM_END, THINK_C, THINK_O};
use inferram::tokenizer::Tokenizer;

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

/// ids of `Hey there! (split emoji) How's it going?`, captured from a
/// greedy `inferram generate --messages '[{"role":"user","content":"Hi"}]'`
const SPLIT_EMOJI: &[u32] = &[18103, 1017, 0, 59720, 233, 2500, 579, 424, 2019, 30];

#[test]
fn streamed_pieces_never_cut_a_character() {
    let Some(tok) = tok() else { return };
    let mut ans = AnswerStream::new(&tok, false);
    let mut acc = String::new();
    let mut pieces = Vec::new();
    for &id in SPLIT_EMOJI {
        let (r, c) = ans.push(id);
        assert!(r.is_empty(), "no think block in this stream");
        if !c.is_empty() {
            acc.push_str(&c);
            pieces.push(c);
        }
    }
    let (_, tail) = ans.finish();
    assert!(tail.is_empty(), "stream ended on a whole character");

    assert_eq!(acc, "Hey there! \u{1F44B} How's it going?");
    assert_eq!(acc, ans.content());
    // no replacement characters anywhere, and the pieces are strictly
    // prefix-growing: a client that appends them sees each character once
    for p in &pieces {
        assert!(!p.contains('\u{FFFD}'), "cut character emitted: {:?}", p);
    }
    assert!(
        pieces.iter().all(|p| p.len() < 24),
        "a piece grew past one token: text was re-sent ({:?})",
        pieces
    );
    // the old per-step approach (re-decode the whole prefix, diff against what
    // was sent) produced a replacement character here: proving the naive
    // prefix decode really is invalid UTF-8 mid-emoji, which is what forced it
    // into the "send everything again" fallback
    let naive = tok.decode(&SPLIT_EMOJI[..4]);
    assert!(
        naive.contains('\u{FFFD}'),
        "expected the split-emoji prefix to decode lossily, got {:?}",
        naive
    );
    assert!(!acc.contains('\u{FFFD}'), "streamed text: {:?}", acc);
}

#[test]
fn one_shot_and_streamed_text_agree() {
    let Some(tok) = tok() else { return };
    let mut ans = AnswerStream::new(&tok, false);
    for &id in SPLIT_EMOJI {
        ans.push(id);
    }
    ans.finish();
    // equals the one-shot decode for an all-printable stream
    assert_eq!(ans.content(), tok.decode(SPLIT_EMOJI));
}

#[test]
fn think_tags_route_to_reasoning() {
    let Some(tok) = tok() else { return };
    let think_o = tok.token_id(THINK_O).expect("think open tag in vocab");
    let think_c = tok.token_id(THINK_C).expect("think close tag in vocab");
    let im_end = tok.token_id(IM_END).expect("im_end in vocab");
    let hi = tok.encode("Working. ", true).unwrap();
    let ok = tok.encode("Done.", true).unwrap();

    // reasoning, then the answer, then the stop token
    let mut ids: Vec<u32> = vec![think_o];
    ids.extend(&hi);
    ids.push(think_c);
    ids.extend(&ok);
    ids.push(im_end);

    // the prompt ended inside the think block
    let mut ans = AnswerStream::new(&tok, true);
    let mut streamed = String::new();
    for &id in &ids {
        let (r, c) = ans.push(id);
        streamed.push_str(&r);
        streamed.push_str(&c);
    }
    ans.finish();
    assert_eq!(ans.reasoning(), "Working. ");
    assert_eq!(ans.content(), "Done.");
    // the tags themselves are not text
    assert!(!streamed.contains("think>"), "tags leaked: {:?}", streamed);
}

#[test]
fn im_end_is_the_stop_signal() {
    let Some(tok) = tok() else { return };
    let stop = tok.stop_ids();
    let im_end = tok.token_id(IM_END).expect("im_end in vocab");
    assert!(stop.contains(&im_end), "stop ids {:?} must hold eos", stop);

    // logits peaked on im_end: a step must STOP here, not dodge the token
    let vocab = tok.vocab_size();
    let mut logits = vec![-20.0f32; vocab];
    logits[100] = 3.0;
    logits[im_end as usize] = 9.0;
    let mut rng = SplitMix64::new(11);
    assert_eq!(sample_step(&logits, 0.0, 0, 1.0, &mut rng, &stop), None);
    assert_eq!(sample_step(&logits, 0.7, 0, 1.0, &mut rng, &stop), None);
    // and the ids are not hard-masked inside the sampler itself
    logits[im_end as usize] = f32::NEG_INFINITY;
    assert_eq!(
        sample_step(&logits, 0.7, 0, 1.0, &mut rng, &stop),
        Some(100),
        "with eos prohibited the step falls back to the next token"
    );
    // with im_end at -inf the OLD behaviour (a blanket control-range mask) is
    // what used to happen at any temp > 0: never stop. Prove it is gone by
    // peaking on another control id that is not a stop token.
    let think_o = tok.token_id(THINK_O).unwrap();
    let mut l2 = vec![-20.0f32; vocab];
    l2[think_o as usize] = 9.0;
    assert_eq!(
        sample_step(&l2, 0.7, 0, 1.0, &mut rng, &stop),
        Some(think_o),
        "control tokens outside the stop set stay samplable"
    );
}
