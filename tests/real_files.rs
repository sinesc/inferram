//! Integration tests against the real Qwen4-35B-A3B artifacts.
//! Skipped (with a note) when the model files are not present.

use std::path::Path;

const SHARD0: &str = "/media/dennis/storage/Models/LLMs/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf";
const ENGRAM: &str = "/media/dennis/storage/Models/LLMs/!shared/Qwen4-35B-A3B-engram-Q8_0.gguf";

fn skip_if_missing(path: &str) -> bool {
    if !Path::new(path).exists() {
        eprintln!("skipping: {} not present", path);
        return true;
    }
    false
}

#[test]
fn shard0_metadata_and_tensors() {
    if skip_if_missing(SHARD0) {
        return;
    }
    let g = inferram::gguf::GgufFile::open(Path::new(SHARD0)).unwrap();

    // header
    assert_eq!(g.version(), 3);
    assert_eq!(g.tensors().len(), 911);

    // metadata: architecture + key constants
    let m = g.meta();
    assert_eq!(m.get_str("general.architecture"), Some("qwen4exp"));
    assert_eq!(m.get_str("general.name"), Some("Qwen4-35B-A3B"));
    assert_eq!(m.get_u64("qwen4exp.block_count"), Some(41));
    assert_eq!(m.get_u64("qwen4exp.context_length"), Some(1048576));
    assert_eq!(m.get_u64("qwen4exp.embedding_length"), Some(2048));
    assert_eq!(m.get_u64("qwen4exp.expert_count"), Some(256));
    assert_eq!(m.get_u64("qwen4exp.expert_used_count"), Some(8));
    assert_eq!(m.get_u64("qwen4exp.hyper_connection.count"), Some(4));
    assert_eq!(m.get_u64("qwen4exp.hyper_connection.low_rank"), Some(256));
    assert_eq!(m.get_u64("qwen4exp.ssm.state_size"), Some(128));
    assert_eq!(m.get_u64("qwen4exp.ssm.inner_size"), Some(4096));
    assert_eq!(
        m.arr_int("qwen4exp.rope.dimension_sections"),
        Some(vec![11, 11, 10, 0])
    );
    assert_eq!(m.get_f64("qwen4exp.rope.freq_base"), Some(1e7));
    assert_eq!(
        m.arr_int("qwen4exp.attention.compress_ratios")
            .map(|v| v.len()),
        Some(41)
    );
    assert_eq!(
        m.arr_bool("qwen4exp.attention.recurrent_layers")
            .map(|v| v.len()),
        Some(41)
    );
    // PLE hash constants are u64 arrays
    assert_eq!(
        m.arr_u64("qwen4exp.ple.layer_multipliers").map(|v| v.len()),
        Some(3)
    );
    assert_eq!(
        m.arr_u64("qwen4exp.ple.head_offsets").map(|v| v.len()),
        Some(16)
    );
    assert_eq!(
        m.arr_u64("qwen4exp.ple.head_vocab_sizes").map(|v| v.len()),
        Some(16)
    );
    // tokenizer
    assert_eq!(
        m.arr_str("tokenizer.ggml.tokens").map(|v| v.len()),
        Some(248320)
    );
    assert_eq!(
        m.arr_str("tokenizer.ggml.merges").map(|v| v.len()),
        Some(247587)
    );
    assert_eq!(m.get_u64("tokenizer.ggml.eos_token_id"), Some(248046));
    assert_eq!(
        m.arr_int("tokenizer.ggml.token_type").map(|v| v.len()),
        Some(248320)
    );

    // known tensor records
    let te = g.tensor("token_embd.weight").unwrap();
    assert_eq!(te.dims, vec![2048, 248320]);
    assert_eq!(te.dtype, 13); // Q5_K
    let out = g.tensor("output.weight").unwrap();
    assert_eq!(out.dims, vec![2048, 248320]);
    assert_eq!(out.dtype, 8); // Q8_0
    let gate = g.tensor("blk.0.ffn_gate_exps.weight").unwrap();
    assert_eq!(gate.dims, vec![2048, 512, 256]);
    assert_eq!(gate.dtype, 23); // IQ4_XS
    let qkv = g.tensor("blk.0.attn_qkv_gate.weight").unwrap();
    assert_eq!(qkv.dims, vec![2048, 12288]);
    assert_eq!(qkv.dtype, 8); // Q8_0
    let ba = g.tensor("blk.0.ssm_beta_alpha.weight").unwrap();
    assert_eq!(ba.dims, vec![2048, 64]);
    let di = g.tensor("blk.0.hc_attn_down_inject.weight").unwrap();
    assert_eq!(di.dims, vec![8192, 260]);
    let ple_k = g.tensor("blk.1.ple_key.weight").unwrap();
    assert_eq!(ple_k.dims, vec![2048, 8192]);
    assert_eq!(ple_k.dtype, 30); // BF16
                                 // MTP block exists but is out of prototype scope
    assert!(g.tensor("blk.40.nextn.enorm.weight").is_some());
    // PLE only on blk.1
    assert!(g.tensor("blk.0.ple_key.weight").is_none());
    assert!(g.tensor("blk.2.ple_key.weight").is_none());

    // every dtype present must have known geometry
    for t in g.tensors() {
        assert!(
            inferram::gguf::block_geometry(t.dtype).is_some(),
            "tensor {} has unknown dtype {}",
            t.name,
            t.dtype
        );
    }

    // tensor payloads resolve inside the mapping
    for t in g.tensors() {
        let data = g
            .tensor_data(t)
            .unwrap_or_else(|e| panic!("{}: {}", t.name, e));
        assert_eq!(data.len() as u64, t.byte_size().unwrap());
    }

    // bracket/geometry validation
    g.validate_layout().unwrap();
}

#[test]
fn engram_shard() {
    if skip_if_missing(ENGRAM) {
        return;
    }
    let g = inferram::gguf::GgufFile::open(Path::new(ENGRAM)).unwrap();

    assert_eq!(g.version(), 3);
    assert_eq!(g.tensors().len(), 1);
    let t = &g.tensors()[0];
    assert_eq!(t.name, "per_layer_token_embd.weight");
    assert_eq!(t.dims, vec![128, 160003584]);
    assert_eq!(t.dtype, 8); // Q8_0
                            // 128 values = 4 Q8_0 blocks of 32 = 4 * 34 = 136 bytes per row
    assert_eq!(t.byte_size(), Some(160003584 * 136));

    let m = g.meta();
    assert_eq!(m.get_u64("split.no"), Some(1));
    assert_eq!(m.get_u64("split.count"), Some(2));
    assert_eq!(m.get_u64("split.tensors.count"), Some(912));

    g.validate_layout().unwrap();
}

#[test]
fn pair_cross_validation() {
    if skip_if_missing(SHARD0) || skip_if_missing(ENGRAM) {
        return;
    }
    let pair = inferram::gguf::open_model_pair(Path::new(SHARD0), Path::new(ENGRAM)).unwrap();
    assert_eq!(pair.trunk.tensors().len(), 911);
    assert_eq!(pair.engram.tensors().len(), 1);

    // spot-check a gather row of the engram table resolves (row 0 and a mid row)
    let t = &pair.engram.tensors()[0];
    let data = pair.engram.tensor_data(t).unwrap();
    for row in [0u64, 1, 10000019, 160003583] {
        let start = row * 136;
        assert!(start + 136 <= data.len() as u64, "row {} out of range", row);
    }
}
