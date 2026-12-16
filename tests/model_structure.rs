//! Structural validation of the loaded model: every tensor the forward pass
//! needs exists with the shape the architecture implies. Runs on mmap only
//! (a few MB of small tensors are touched), so it is safe without the ~46 GB
//! the actual forward pass needs. Set INFERRAM_GGUF / INFERRAM_ENGRAM to
//! override the default artifact paths.

use std::path::{Path, PathBuf};

use inferram::backend::cpu::model::{Model, Session};
use inferram::gguf::GgufFile;

const TRUNK: &str = "/media/dennis/storage/Models/LLMs/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf";
const ENGRAM: &str = "/media/dennis/storage/Models/LLMs/!shared/Qwen4-35B-A3B-engram-Q8_0.gguf";

fn artifacts() -> Option<(PathBuf, PathBuf)> {
    let trunk = std::env::var("INFERRAM_GGUF").unwrap_or_else(|_| TRUNK.to_string());
    let engram = std::env::var("INFERRAM_ENGRAM").unwrap_or_else(|_| ENGRAM.to_string());
    if !Path::new(&trunk).exists() || !Path::new(&engram).exists() {
        return None;
    }
    Some((PathBuf::from(trunk), PathBuf::from(engram)))
}

#[test]
fn model_loads_and_validates() {
    let Some((trunk, engram)) = artifacts() else {
        return;
    };
    let m = Model::open(&trunk, Some(&engram)).expect("model open");

    let a = &m.arch;
    assert_eq!(a.n_layer, 40);
    assert_eq!(a.n_embd, 2048);
    assert_eq!(a.vocab, 248320);
    assert_eq!(a.ple_layers, vec![1]);

    // QSA config
    assert_eq!(a.compress_ratios.len(), 40);
    assert_eq!(a.indexer_n_heads, 4);
    assert_eq!(a.indexer_dim, 128);
    assert_eq!(a.indexer_top_k, 2048);
    for il in 0..40 {
        assert!(
            (a.compress_ratios[il] > 0) == !a.recurrent[il],
            "layer {}",
            il
        );
    }

    // session state sizes
    let s = Session::new(a, 2048).expect("session");
    assert_eq!(s.kv.len(), 10); // full-attention layers
    assert_eq!(s.ssm.len(), 30); // GDN layers
    assert_eq!(s.kv[0].k.len(), 2048 * 2 * 256);
    assert_eq!(s.ssm[0].state.len(), 128 * 128 * 32);
    assert_eq!(s.ple_hist.len(), 9 * 8192);
    // QSA: every full-attention layer carries an indexer key cache
    assert_eq!(s.indexer.len(), 10);
    assert_eq!(s.indexer[0].keys.len(), 2048 * 128);
}

// Indexer tensor existence/shapes are validated inside Model::open (see
// validate_and_prepare); a missing or misshapen indexer tensor fails the
// model_loads_and_validates test above.

#[test]
fn forward_rejects_bad_input() {
    let Some((trunk, engram)) = artifacts() else {
        return;
    };
    let m = Model::open(&trunk, Some(&engram)).expect("model open");
    let mut s = Session::new(&m.arch, 8).expect("session");

    // empty token list
    assert!(m.forward(&mut s, &[]).is_err());

    // out-of-vocabulary token
    assert!(m.forward(&mut s, &[999_999]).is_err());

    // context cap (QSA indexer not implemented)
    let ids = vec![198u32; 9];
    assert!(m.forward(&mut s, &ids).is_err());
}

#[test]
fn engram_table_covers_ple_ranges() {
    let Some((trunk, engram)) = artifacts() else {
        return;
    };
    let g = GgufFile::open(&engram).expect("engram open");
    let m = Model::open(&trunk, Some(&engram)).expect("model open");
    let t = g.tensor("per_layer_token_embd.weight").expect("ple table");
    let rows = t.dims[1];
    let a = &m.arch;
    for h in 0..a.ple_n_heads {
        let max_row = a.ple_offsets[h] as u64 + a.ple_vocab_sizes[h] as u64;
        assert!(max_row <= rows, "head {} range exceeds table rows", h);
    }
}
