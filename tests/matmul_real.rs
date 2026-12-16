//! matmul_q bit-identity vs per-row matvec_q on REAL model tensors, covering
//! every dtype present in the artifact. Skipped when the model files are
//! absent. This is the P0 gate for prefill batching: batched matmul must be
//! f32-bit-identical to B independent matvecs.

use std::collections::BTreeMap;
use std::path::Path;

const TRUNK: &str = "/media/dennis/storage/Models/LLMs/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf";

#[test]
fn matmul_bit_identical_on_real_tensors() {
    let path = std::env::var("INFERRAM_GGUF").unwrap_or_else(|_| TRUNK.to_string());
    if !Path::new(&path).exists() {
        eprintln!("SKIP: {} not found", path);
        return;
    }
    let g = inferram::gguf::GgufFile::open(Path::new(&path)).expect("open");

    // one representative tensor per dtype (first encountered)
    let mut by_dtype: BTreeMap<u32, &inferram::gguf::TensorInfo> = BTreeMap::new();
    for t in g.tensors() {
        by_dtype.entry(t.dtype).or_insert(t);
    }
    assert!(!by_dtype.is_empty(), "no tensors found");

    let b = 8usize; // batch rows
    let mut rng = inferram::sampler::SplitMix64::new(0xC0FFEE);
    let mut checked = 0usize;

    for (&dtype, t) in &by_dtype {
        let n_in = t.dims[0] as usize;
        let n_out: usize = t.dims[1..].iter().map(|&d| d as usize).product();
        if n_in == 0 || n_out == 0 {
            continue;
        }
        let n_out = n_out.min(64); // cap columns for speed; columns are independent
        let data = g.tensor_data(t).expect("tensor data");

        let mut x = vec![0.0f32; b * n_in];
        for v in x.iter_mut() {
            *v = ((rng.next_f64() - 0.5) * 4.0) as f32;
        }
        let mut y = vec![0.0f32; b * n_out];
        inferram::backend::cpu::kernels::matmul_q(dtype, data, &x, &mut y, b, n_in, n_out)
            .unwrap_or_else(|e| panic!("matmul_q dtype {}: {}", dtype, e));
        for r in 0..b {
            let mut want = vec![0.0f32; n_out];
            inferram::backend::cpu::kernels::matvec_q(
                dtype,
                data,
                &x[r * n_in..(r + 1) * n_in],
                &mut want,
                n_in,
                n_out,
            )
            .unwrap_or_else(|e| panic!("matvec_q dtype {}: {}", dtype, e));
            for o in 0..n_out {
                assert_eq!(
                    y[r * n_out + o].to_bits(),
                    want[o].to_bits(),
                    "dtype {} tensor {} row {} col {}",
                    dtype,
                    t.name,
                    r,
                    o
                );
            }
        }
        checked += 1;
        println!(
            "  dtype {:>2} {:<40} n_in={} n_out={} B={}",
            dtype, t.name, n_in, n_out, b
        );
    }
    assert!(checked >= 5, "expected several dtypes, checked {}", checked);
}
