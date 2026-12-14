//! Dequantize slices of real model tensors and sanity-check the results.
//! Bit-exactness against the C++ reference is verified out-of-band (see the
//! cross-check in scripts/); this test guards against regressions without
//! needing the C++ harness. Skipped when the model files are not present.

use std::path::Path;

const SHARD0: &str = "/media/dennis/storage/Models/LLMs/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf";

/// Dequantize `n` elements of a tensor starting at element `first` (block-aligned)
/// and check plausibility: all finite, magnitudes bounded, not all zeros.
fn check_range(g: &inferram::gguf::GgufFile, tensor: &str, first: u64, n: u64) {
    let t = g
        .tensor(tensor)
        .unwrap_or_else(|| panic!("tensor {} not found", tensor));
    let (elems, bytes) = inferram::gguf::block_geometry(t.dtype).expect("known dtype");
    assert_eq!(first % elems as u64, 0, "first must be block-aligned");
    assert_eq!(n % elems as u64, 0, "n must be block-aligned");
    let start_byte = first / elems as u64 * bytes as u64;
    let len = n / elems as u64 * bytes as u64;
    let data = g
        .tensor_data_range(t, start_byte, len)
        .unwrap_or_else(|e| panic!("{}: {}", tensor, e));
    let mut out = vec![0f32; n as usize];
    inferram::dequant::dequant_tensor(t.dtype, data, &mut out)
        .unwrap_or_else(|e| panic!("{}: {}", tensor, e));

    let mut nonzero = 0usize;
    let mut max_abs = 0f32;
    for (i, &v) in out.iter().enumerate() {
        assert!(v.is_finite(), "{}: element {} is not finite", tensor, i);
        let a = v.abs();
        if a > 1000.0 {
            panic!("{}: element {} out of plausible range: {}", tensor, i, v);
        }
        if v != 0.0 {
            nonzero += 1;
        }
        max_abs = max_abs.max(a);
    }
    assert!(nonzero > 0, "{}: all values are zero", tensor);
    println!(
        "  {:<44} dtype {:>2}  n={}  nonzero={}  max|v|={:.4}",
        tensor, t.dtype, n, nonzero, max_abs
    );
}

#[test]
fn dequant_real_tensor_slices() {
    if !Path::new(SHARD0).exists() {
        eprintln!("skipping: {} not present", SHARD0);
        return;
    }
    let g = inferram::gguf::GgufFile::open(Path::new(SHARD0)).unwrap();

    // one tensor per dtype present in this artifact family, plus mid-tensor ranges
    check_range(&g, "token_embd.weight", 0, 2560); // Q5_K
    check_range(&g, "token_embd.weight", 248320000, 2560); // Q5_K, mid-tensor
    check_range(&g, "blk.0.ffn_gate_exps.weight", 0, 2560); // IQ4_XS
    check_range(&g, "blk.10.ffn_gate_exps.weight", 0, 2560); // Q4_K
    check_range(&g, "blk.32.ffn_down_exps.weight", 0, 2560); // Q6_K
    check_range(&g, "blk.0.attn_qkv_gate.weight", 0, 8192); // Q8_0
    check_range(&g, "blk.1.ple_key.weight", 0, 4096); // BF16
    check_range(&g, "blk.1.ple_conv1d.weight", 0, 1024); // F16
    check_range(&g, "blk.0.ffn_gate_inp.weight", 0, 4096); // F32
    check_range(&g, "output.weight", 0, 8192); // Q8_0, lm head

    // the engram table too, when present
    let engram = "/media/dennis/storage/Models/LLMs/!shared/Qwen4-35B-A3B-engram-Q8_0.gguf";
    if Path::new(engram).exists() {
        let e = inferram::gguf::GgufFile::open(Path::new(engram)).unwrap();
        check_range(&e, "per_layer_token_embd.weight", 0, 128); // Q8_0, 4 blocks
    } else {
        eprintln!("skipping engram check: {} not present", engram);
    }
}
