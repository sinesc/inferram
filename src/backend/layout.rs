//! Shared tensor-layout validation: every tensor the forward pass needs,
//! with the shape the arch implies. Backend-agnostic - both `backend::cpu`
//! and `backend::nvidia` run this before placing weights. Runs on the mmap
//! only; no weight data is touched.

use std::collections::HashMap;

use crate::arch::Arch;
use crate::backend::cpu::model::ModelError;
use crate::gguf::GgufFile;

type R<T> = Result<T, ModelError>;

fn err<T>(msg: impl Into<String>) -> R<T> {
    Err(ModelError(msg.into()))
}

/// Check that every tensor the forward pass needs exists with the shape the
/// arch implies, and that the engram shard has the PLE table.
pub fn validate_layout(trunk: &GgufFile, engram: Option<&GgufFile>, a: &Arch) -> R<()> {
    let wmap: HashMap<&str, usize> = trunk
        .tensors()
        .iter()
        .enumerate()
        .map(|(i, t)| (t.name.as_str(), i))
        .collect();
    let need = |name: &str, dims: &[u64]| -> R<()> {
        let &idx = wmap
            .get(name)
            .ok_or_else(|| ModelError(format!("missing tensor {}", name)))?;
        let info = &trunk.tensors()[idx];
        if info.dims.as_slice() != dims {
            return err(format!(
                "tensor {} has dims {:?}, expected {:?}",
                name, info.dims, dims
            ));
        }
        Ok(())
    };

    need("token_embd.weight", &[a.n_embd as u64, a.vocab as u64])?;
    // output is technically optional (tied embeddings); this artifact has it
    if wmap.contains_key("output.weight") {
        need("output.weight", &[a.n_embd as u64, a.vocab as u64])?;
    }
    need("output_hc_norm.weight", &[(a.hc_dim) as u64])?;
    need(
        "output_hc_down.weight",
        &[(a.hc_dim) as u64, (a.hc_low_rank) as u64],
    )?;
    need(
        "output_hc_up.weight",
        &[(a.hc_low_rank) as u64, (a.hc_dim) as u64],
    )?;

    for il in 0..a.n_layer {
        let b = format!("blk.{}.", il);
        // HC modules (both sublayers)
        for side in ["attn", "ffn"] {
            need(&format!("{}hc_{}_norm.weight", b, side), &[a.hc_dim as u64])?;
            need(
                &format!("{}hc_{}_down_inject.weight", b, side),
                &[a.hc_dim as u64, (a.hc_low_rank + a.hc_count) as u64],
            )?;
            need(
                &format!("{}hc_{}_up.weight", b, side),
                &[a.hc_low_rank as u64, a.hc_dim as u64],
            )?;
        }
        // MoE
        need(
            &format!("{}ffn_gate_inp.weight", b),
            &[a.n_embd as u64, a.n_expert as u64],
        )?;
        need(
            &format!("{}ffn_gate_inp_shexp.weight", b),
            &[a.n_embd as u64],
        )?;
        need(
            &format!("{}ffn_gate_shexp.weight", b),
            &[a.n_embd as u64, a.n_ff_shexp as u64],
        )?;
        need(
            &format!("{}ffn_up_shexp.weight", b),
            &[a.n_embd as u64, a.n_ff_shexp as u64],
        )?;
        need(
            &format!("{}ffn_down_shexp.weight", b),
            &[a.n_ff_shexp as u64, a.n_embd as u64],
        )?;
        need(
            &format!("{}ffn_gate_exps.weight", b),
            &[a.n_embd as u64, a.n_ff_exp as u64, a.n_expert as u64],
        )?;
        need(
            &format!("{}ffn_up_exps.weight", b),
            &[a.n_embd as u64, a.n_ff_exp as u64, a.n_expert as u64],
        )?;
        need(
            &format!("{}ffn_down_exps.weight", b),
            &[a.n_ff_exp as u64, a.n_embd as u64, a.n_expert as u64],
        )?;

        if a.recurrent[il] {
            need(
                &format!("{}attn_qkv_gate.weight", b),
                &[
                    a.n_embd as u64,
                    (2 * a.ssm_state * a.ssm_k_heads + 2 * a.ssm_inner) as u64,
                ],
            )?;
            need(
                &format!("{}ssm_beta_alpha.weight", b),
                &[a.n_embd as u64, (2 * a.ssm_v_heads) as u64],
            )?;
            need(&format!("{}ssm_a", b), &[a.ssm_v_heads as u64])?;
            need(&format!("{}ssm_dt.bias", b), &[a.ssm_v_heads as u64])?;
            need(
                &format!("{}ssm_conv1d.weight", b),
                &[a.ssm_conv_kernel as u64, a.ssm_conv_channels as u64],
            )?;
            need(&format!("{}ssm_norm.weight", b), &[a.ssm_state as u64])?;
            need(
                &format!("{}ssm_out.weight", b),
                &[a.ssm_inner as u64, a.n_embd as u64],
            )?;
        } else {
            need(
                &format!("{}attn_q.weight", b),
                &[
                    a.n_embd as u64,
                    (2 * a.head_dim * a.n_head) as u64, // q|gate interleaved per head
                ],
            )?;
            need(
                &format!("{}attn_k.weight", b),
                &[a.n_embd as u64, (a.head_dim * a.n_head_kv) as u64],
            )?;
            need(
                &format!("{}attn_v.weight", b),
                &[a.n_embd as u64, (a.head_dim * a.n_head_kv) as u64],
            )?;
            need(
                &format!("{}attn_output.weight", b),
                &[(a.head_dim * a.n_head) as u64, a.n_embd as u64],
            )?;
            need(&format!("{}attn_q_norm.weight", b), &[a.head_dim as u64])?;
            need(&format!("{}attn_k_norm.weight", b), &[a.head_dim as u64])?;
            if a.compress_ratios.get(il).copied().unwrap_or(0) > 0 {
                need(
                    &format!("{}indexer.q_proj.weight", b),
                    &[a.n_embd as u64, (a.indexer_n_heads * a.indexer_dim) as u64],
                )?;
                need(
                    &format!("{}indexer.k_proj.weight", b),
                    &[a.n_embd as u64, a.indexer_dim as u64],
                )?;
                need(
                    &format!("{}indexer.q_norm.weight", b),
                    &[a.indexer_dim as u64],
                )?;
                need(
                    &format!("{}indexer.k_norm.weight", b),
                    &[a.indexer_dim as u64],
                )?;
            }
        }

        if a.ple_layers.contains(&il) {
            need(
                &format!("{}ple_key.weight", b),
                &[a.n_embd as u64, a.hc_dim as u64],
            )?;
            need(
                &format!("{}ple_value.weight", b),
                &[a.n_embd as u64, a.n_embd as u64],
            )?;
            for n in ["key", "query", "conv"] {
                need(&format!("{}ple_norm_{}.weight", b, n), &[a.hc_dim as u64])?;
            }
            need(
                &format!("{}ple_conv1d.weight", b),
                &[a.ple_conv_kernel as u64, a.hc_dim as u64],
            )?;
        }
    }

    // engram table presence
    if !a.ple_layers.is_empty() {
        let e = engram.ok_or_else(|| ModelError("PLE requires the engram file".to_string()))?;
        let t = e
            .tensor("per_layer_token_embd.weight")
            .ok_or_else(|| ModelError("engram: per_layer_token_embd.weight missing".into()))?;
        if t.dims.len() != 2 || t.dims[0] as usize != a.ple_embd_per_layer {
            return err(format!(
                "engram per_layer_token_embd has dims {:?}, expected [{}, n]",
                t.dims, a.ple_embd_per_layer
            ));
        }
    }
    Ok(())
}
