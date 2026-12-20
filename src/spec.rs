//! Shared speculative (MTP) decoding round.
//!
//! The caller emits the pending token first, then calls `spec_round`
//! repeatedly. A round drafts tokens with the backend MTP drafter, verifies
//! the window against the target, samples target tokens row by row (the same
//! `sampler::sample` draw plain decoding uses), and commits only the rows
//! supported by emitted target tokens. A draft is accepted only when the
//! target's own draw equals it; a mismatch emits that target draw and drops
//! the rest of the window, so output is distribution-exact for both greedy
//! and sampled requests.

use crate::backend::{Backend, BackendSession, R};
use crate::sampler::{self, SplitMix64};

pub struct SpecRound {
    /// True when generation must stop (stop token or callback asked to stop).
    pub stopped: bool,
    /// True when the stop came from a model stop token (finish = "stop").
    pub stop_token: bool,
    /// Pending target token for the next round when `!stopped`.
    pub next_pending: Option<u32>,
    /// Number of new tokens emitted this round (callback calls, including the
    /// row that requested a stop).
    pub emitted: usize,
}

/// Run one speculative round for `pending` (already emitted and sampled from
/// the previous target logits). `emit` is called for every new non-stop token;
/// returning false requests stopping after that token (max_tokens, stop
/// string, client cancel). `max_new` caps emitted tokens in this round (0 is
/// treated as unlimited by callers that already checked the budget; pass
/// `usize::MAX` for no cap).
#[allow(clippy::too_many_arguments)]
pub fn spec_round<F>(
    model: &dyn Backend,
    sess: &mut dyn BackendSession,
    pending: u32,
    k: usize,
    temp: f32,
    top_k: usize,
    top_p: f32,
    rng: &mut SplitMix64,
    stop_ids: &[u32],
    max_new: usize,
    mut emit: F,
) -> R<SpecRound>
where
    F: FnMut(u32) -> bool,
{
    let timing = std::env::var_os("INFERRAM_SPEC_TIMING").is_some();
    let t0 = std::time::Instant::now();
    let k = k.min(model.spec_drafts_max());
    let drafts = model.spec_drafts(sess, pending, k)?;
    let td = t0.elapsed().as_secs_f64() * 1e3;
    let n_drafts = drafts.len();
    let mut window = Vec::with_capacity(n_drafts + 1);
    window.push(pending);
    window.extend_from_slice(&drafts);
    let tv0 = std::time::Instant::now();
    let rows = model.spec_verify(sess, &window)?;
    let tv = tv0.elapsed().as_secs_f64() * 1e3;
    if rows.len() != window.len() {
        return Err(crate::backend::cpu::model::ModelError(format!(
            "spec verify returned {} rows for window {}",
            rows.len(),
            window.len()
        )));
    }
    let mut emitted = 0usize;
    let mut accepted_rows = 0usize;
    let mut next_tok = 0u32;
    let mut stopped = false;
    let mut stop_token = false;
    for j in 0..=n_drafts {
        let Some(tok) = sampler::sample(&rows[j], temp, top_k, top_p, rng) else {
            // no samplable token: terminal stop before feeding anything new
            accepted_rows = j + 1;
            next_tok = 0;
            stopped = true;
            stop_token = true;
            break;
        };
        let is_match = j < n_drafts && tok == drafts[j];
        let is_stop = stop_ids.contains(&tok);
        if is_stop {
            // the sampled stop token itself is not emitted or fed; keep the
            // rows up to (and including) the predicting row j
            accepted_rows = j + 1;
            next_tok = tok;
            stopped = true;
            stop_token = true;
            break;
        }
        if emitted >= max_new {
            // caller already reached its budget before this token; stop
            // without emitting or feeding it (row j was still verified)
            accepted_rows = j + 1;
            next_tok = tok;
            stopped = true;
            break;
        }
        let cont = emit(tok);
        emitted += 1;
        if !cont {
            // the emitted token is the last one (stop string / limit / cancel):
            // plain decoding does not feed the token after emitting it, so
            // keep rows 0..j (the predicting row j) and leave tok pending.
            accepted_rows = j + 1;
            next_tok = tok;
            stopped = true;
            break;
        }
        if is_match {
            continue;
        }
        accepted_rows = j + 1;
        next_tok = tok;
        break;
    }
    if accepted_rows == 0 {
        accepted_rows = 1;
    }
    let tc0 = std::time::Instant::now();
    model.spec_commit(sess, &window, accepted_rows, next_tok)?;
    if timing {
        eprintln!(
            "spec round: drafts={} window={} accepted_rows={} emitted={} draft_ms={:.1} verify_ms={:.1} commit_ms={:.1} drafts={:?}",
            n_drafts,
            window.len(),
            accepted_rows,
            emitted,
            td,
            tv,
            tc0.elapsed().as_secs_f64() * 1e3,
            drafts
        );
    }
    Ok(SpecRound {
        stopped,
        stop_token,
        next_pending: (!stopped).then_some(next_tok),
        emitted,
    })
}
