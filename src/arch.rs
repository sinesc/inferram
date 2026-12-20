//! qwen4exp architecture: the configuration the forward pass needs, parsed
//! from the trunk GGUF's metadata.
//!
//! Key names and semantics follow Strata's vendored llama.cpp
//! (`src/models/qwen4exp.cpp::load_arch_hparams`). The MTP block
//! (`nextn_predict_layers`, blk.40) is excluded: `n_layer` counts trunk
//! layers only.

use crate::gguf::GgufFile;

#[derive(Debug)]
pub struct ArchError(pub String);

impl std::fmt::Display for ArchError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

#[derive(Clone)]
pub struct Arch {
    // ---- basics -------------------------------------------------------------
    /// trunk layers (block_count minus the MTP predict layers)
    pub n_layer: usize,
    pub block_count: usize,
    /// number of MTP draft blocks at the tail of the file (0 if none)
    pub n_mtp: usize,
    /// compress ratio of the first MTP block (0 if absent/unused)
    pub mtp_compress_ratio: usize,
    pub n_embd: usize,
    pub vocab: usize,
    pub rms_eps: f32,
    pub context_length: usize,

    // ---- full attention (i % 4 == 3 layers) ----------------------------------
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    /// rope pairs rotated, per section (sections sum * 2 == rope_dim_count)
    pub rope_sections: [usize; 4],
    pub rope_dim_count: usize,
    pub rope_freq_base: f64,

    // ---- hyper-connections ---------------------------------------------------
    pub hc_count: usize,
    pub hc_low_rank: usize,

    // ---- MoE -----------------------------------------------------------------
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub n_ff_exp: usize,
    pub n_ff_shexp: usize,

    // ---- GDN / SSM ------------------------------------------------------------
    /// per-layer recurrence flag (trunk layers only)
    pub recurrent: Vec<bool>,
    pub ssm_state: usize,
    pub ssm_k_heads: usize,
    pub ssm_v_heads: usize,
    pub ssm_inner: usize,
    pub ssm_conv_kernel: usize,

    // ---- PLE -------------------------------------------------------------------
    /// layer indices carrying the PLE module (trunk-layer numbering)
    pub ple_layers: Vec<usize>,
    pub ple_ngram: usize,
    pub ple_heads_per_ngram: usize,
    pub ple_conv_kernel: usize,
    pub ple_eos: u32,
    pub ple_image_tok: u32,
    pub ple_embd_per_layer: usize,
    pub ple_multipliers: Vec<u64>,
    pub ple_offsets: Vec<u32>,
    pub ple_vocab_sizes: Vec<u32>,

    // ---- QSA / lightning indexer ------------------------------------------------
    /// per-layer QSA compress ratio (0 = dense/GDN layer, >0 = QSA with blocks
    /// of that many positions); trunk-layer length
    pub compress_ratios: Vec<usize>,
    /// indexer query heads (q_proj outputs head_count * key_length)
    pub indexer_n_heads: usize,
    /// indexer key/query dim
    pub indexer_dim: usize,
    /// indexer selection budget (cells); selection width is top_k + ratio - 1
    pub indexer_top_k: usize,

    // ---- derived -----------------------------------------------------------------
    /// n_embd * hc_count (the wide residual width)
    pub hc_dim: usize,
    /// PLE gather heads: (ngram - 1) * heads_per_ngram
    pub ple_n_heads: usize,
    /// PLE embedding width: ple_n_heads * ple_embd_per_layer
    pub ple_embd: usize,
    /// conv channels of the GDN token mixer: 2 * state * k_heads + state * v_heads
    pub ssm_conv_channels: usize,
    /// GDN state elements per layer: state * state * v_heads
    pub ssm_state_elems: usize,
    /// q heads per kv head
    pub gqa_group: usize,
}

impl Arch {
    pub fn from_gguf(g: &GgufFile) -> Result<Self, ArchError> {
        let req = |key: &str| -> Result<i64, ArchError> {
            g.meta()
                .get_int(key)
                .ok_or_else(|| ArchError(format!("metadata key {} missing", key)))
        };

        let block_count = req("qwen4exp.block_count")? as usize;
        let nextn = g
            .meta()
            .get_int("qwen4exp.nextn_predict_layers")
            .unwrap_or(0)
            .max(0) as usize;
        let n_layer = block_count
            .checked_sub(nextn)
            .ok_or_else(|| ArchError("nextn_predict_layers >= block_count".into()))?;

        let n_embd = req("qwen4exp.embedding_length")? as usize;
        let n_head = req("qwen4exp.attention.head_count")? as usize;
        let n_head_kv = req("qwen4exp.attention.head_count_kv")? as usize;
        let head_dim = req("qwen4exp.attention.key_length")? as usize;
        let value_dim = req("qwen4exp.attention.value_length")? as usize;
        if head_dim != value_dim {
            return Err(ArchError(format!(
                "key_length {} != value_length {} (reference asserts they are equal)",
                head_dim, value_dim
            )));
        }
        if !n_head.is_multiple_of(n_head_kv) {
            return Err(ArchError(
                "head_count not divisible by head_count_kv".into(),
            ));
        }

        let rope_sections_v = g
            .meta()
            .arr_int("qwen4exp.rope.dimension_sections")
            .ok_or_else(|| ArchError("qwen4exp.rope.dimension_sections missing".into()))?;
        if rope_sections_v.len() != 4 {
            return Err(ArchError(
                "rope.dimension_sections must have 4 entries".into(),
            ));
        }
        let rope_sections: [usize; 4] = std::array::from_fn(|i| rope_sections_v[i].max(0) as usize);
        let rope_dim_count = req("qwen4exp.rope.dimension_count")? as usize;
        let sect_sum: usize = rope_sections.iter().sum();
        if sect_sum * 2 != rope_dim_count {
            return Err(ArchError(format!(
                "rope sections sum {} but dimension_count {}",
                sect_sum * 2,
                rope_dim_count
            )));
        }
        let rope_freq_base = g
            .meta()
            .get_f64("qwen4exp.rope.freq_base")
            .ok_or_else(|| ArchError("qwen4exp.rope.freq_base missing".into()))?;

        let rms_eps = g
            .meta()
            .get_f64("qwen4exp.attention.layer_norm_rms_epsilon")
            .ok_or_else(|| ArchError("layer_norm_rms_epsilon missing".into()))?
            as f32;

        let hc_count = req("qwen4exp.hyper_connection.count")? as usize;
        let hc_low_rank = req("qwen4exp.hyper_connection.low_rank")? as usize;
        if hc_count <= 1 {
            return Err(ArchError(format!(
                "hyper_connection.count must be > 1, got {}",
                hc_count
            )));
        }

        let n_expert = req("qwen4exp.expert_count")? as usize;
        let n_expert_used = req("qwen4exp.expert_used_count")? as usize;
        if n_expert_used > n_expert {
            return Err(ArchError("expert_used_count > expert_count".into()));
        }
        let n_ff_exp = req("qwen4exp.expert_feed_forward_length")? as usize;
        let n_ff_shexp = req("qwen4exp.expert_shared_feed_forward_length")? as usize;

        // recurrent layers: the artifact stores the full bool array; the
        // reference falls back to (i + 1) % full_attention_interval != 0 when
        // absent - we require the array (this artifact family has it)
        let recurrent_all = g
            .meta()
            .arr_bool("qwen4exp.attention.recurrent_layers")
            .ok_or_else(|| ArchError("qwen4exp.attention.recurrent_layers missing".into()))?;
        if recurrent_all.len() != block_count {
            return Err(ArchError(format!(
                "recurrent_layers has {} entries, block_count {}",
                recurrent_all.len(),
                block_count
            )));
        }
        let recurrent: Vec<bool> = recurrent_all[..n_layer].to_vec();

        let ssm_state = req("qwen4exp.ssm.state_size")? as usize;
        let ssm_k_heads = req("qwen4exp.ssm.group_count")? as usize;
        let ssm_v_heads = req("qwen4exp.ssm.time_step_rank")? as usize;
        let ssm_inner = req("qwen4exp.ssm.inner_size")? as usize;
        let ssm_conv_kernel = req("qwen4exp.ssm.conv_kernel")? as usize;
        if ssm_state * ssm_v_heads != ssm_inner {
            return Err(ArchError(format!(
                "ssm state_size * time_step_rank != inner_size ({} * {} != {})",
                ssm_state, ssm_v_heads, ssm_inner
            )));
        }
        if !ssm_v_heads.is_multiple_of(ssm_k_heads) {
            return Err(ArchError("ssm v_heads not divisible by k_heads".into()));
        }

        // PLE (optional key group; this artifact has exactly one PLE layer)
        let ple_layers_v = g.meta().arr_int("qwen4exp.ple.layers");
        let (
            ple_layers,
            ple_ngram,
            ple_heads_per_ngram,
            ple_conv_kernel,
            ple_eos,
            ple_image_tok,
            ple_embd_per_layer,
            ple_multipliers,
            ple_offsets,
            ple_vocab_sizes,
        ) = match ple_layers_v {
            None => (
                Vec::new(),
                0,
                0,
                0,
                0,
                0,
                0,
                Vec::new(),
                Vec::new(),
                Vec::new(),
            ),
            Some(layers) => {
                if layers.len() != 1 {
                    return Err(ArchError(format!(
                        "ple.layers lists {} layers; only one is supported",
                        layers.len()
                    )));
                }
                let il = layers[0] as usize;
                if il >= n_layer {
                    return Err(ArchError("PLE layer out of range".into()));
                }
                let ngram = req("qwen4exp.ple.ngram_size")? as usize;
                let hpg = req("qwen4exp.ple.heads_per_ngram")? as usize;
                let ck = req("qwen4exp.ple.conv_kernel")? as usize;
                let eos = req("qwen4exp.ple.eos_token_id")? as u32;
                let img = g.meta().get_int("qwen4exp.ple.image_token_id").unwrap_or(0) as u32;
                let epl = req("qwen4exp.embedding_length_per_layer_input")? as usize;
                let mults = g
                    .meta()
                    .arr_u64("qwen4exp.ple.layer_multipliers")
                    .ok_or_else(|| ArchError("ple.layer_multipliers missing".into()))?;
                if mults.len() != ngram {
                    return Err(ArchError(
                        "ple.layer_multipliers length != ngram_size".into(),
                    ));
                }
                let offs = g
                    .meta()
                    .arr_u64("qwen4exp.ple.head_offsets")
                    .ok_or_else(|| ArchError("ple.head_offsets missing".into()))?;
                let vocs = g
                    .meta()
                    .arr_u64("qwen4exp.ple.head_vocab_sizes")
                    .ok_or_else(|| ArchError("ple.head_vocab_sizes missing".into()))?;
                let n_heads = (ngram - 1) * hpg;
                if offs.len() != n_heads || vocs.len() != n_heads {
                    return Err(ArchError(
                        "ple head offsets/vocab sizes length mismatch".into(),
                    ));
                }
                (
                    vec![il],
                    ngram,
                    hpg,
                    ck,
                    eos,
                    img,
                    epl,
                    mults,
                    offs.iter().map(|&x| x as u32).collect(),
                    vocs.iter().map(|&x| x as u32).collect(),
                )
            }
        };

        // QSA / lightning indexer (optional key group; this artifact has it on
        // every full-attention layer with compress ratio 4)
        let mut mtp_compress_ratio = 0usize;
        let compress_ratios: Vec<usize> =
            match g.meta().arr_int("qwen4exp.attention.compress_ratios") {
                None => vec![0; n_layer],
                Some(r) => {
                    // the artifact lists one entry per BLOCK (including MTP), like
                    // recurrent_layers; trunk entries are the prefix
                    if r.len() != block_count && r.len() != n_layer {
                        return Err(ArchError(format!(
                            "compress_ratios has {} entries, expected {} or {}",
                            r.len(),
                            block_count,
                            n_layer
                        )));
                    }
                    if r.len() == block_count && nextn > 0 {
                        mtp_compress_ratio = r[n_layer].max(0) as usize;
                    }
                    let v: Vec<usize> = r[..n_layer].iter().map(|&x| x.max(0) as usize).collect();
                    // validate against the recurrence flags: GDN layers must be 0,
                    // full-attention layers must be > 0 (this artifact family)
                    for (il, &ratio) in v.iter().enumerate() {
                        if arch_recurrent(&recurrent, il) && ratio != 0 {
                            return Err(ArchError(format!(
                                "compress_ratios[{}] = {} but layer {} is recurrent",
                                il, ratio, il
                            )));
                        }
                        if !arch_recurrent(&recurrent, il) && ratio == 0 {
                            return Err(ArchError(format!(
                                "compress_ratios[{}] = 0 but layer {} is full attention",
                                il, il
                            )));
                        }
                    }
                    v
                }
            };
        let indexer_n_heads = g
            .meta()
            .get_int("qwen4exp.attention.indexer.head_count")
            .unwrap_or(0) as usize;
        let indexer_dim = g
            .meta()
            .get_int("qwen4exp.attention.indexer.key_length")
            .unwrap_or(0) as usize;
        let indexer_top_k = g
            .meta()
            .get_int("qwen4exp.attention.indexer.top_k")
            .unwrap_or(0) as usize;
        let has_qsa = compress_ratios.iter().any(|&r| r > 0);
        if has_qsa && (indexer_n_heads == 0 || indexer_dim == 0 || indexer_top_k == 0) {
            return Err(ArchError(
                "compress_ratios set but indexer.head_count/key_length/top_k missing".into(),
            ));
        }

        let context_length = g.meta().get_u64("qwen4exp.context_length").unwrap_or(0) as usize;

        let hc_dim = hc_count * n_embd;
        let ple_n_heads = if ple_layers.is_empty() {
            0
        } else {
            (ple_ngram - 1) * ple_heads_per_ngram
        };
        let ssm_conv_channels = 2 * ssm_state * ssm_k_heads + ssm_state * ssm_v_heads;

        Ok(Arch {
            n_layer,
            block_count,
            n_mtp: nextn,
            mtp_compress_ratio,
            n_embd,
            vocab: g
                .meta()
                .arr_str("tokenizer.ggml.tokens")
                .map(|t| t.len())
                .unwrap_or(0),
            rms_eps,
            context_length,
            n_head,
            n_head_kv,
            head_dim,
            rope_sections,
            rope_dim_count,
            rope_freq_base,
            hc_count,
            hc_low_rank,
            n_expert,
            n_expert_used,
            n_ff_exp,
            n_ff_shexp,
            recurrent,
            ssm_state,
            ssm_k_heads,
            ssm_v_heads,
            ssm_inner,
            ssm_conv_kernel,
            ple_layers,
            ple_ngram,
            ple_heads_per_ngram,
            ple_conv_kernel,
            ple_eos,
            ple_image_tok,
            ple_embd_per_layer,
            ple_multipliers,
            ple_offsets,
            ple_vocab_sizes,
            compress_ratios,
            indexer_n_heads,
            indexer_dim,
            indexer_top_k,
            hc_dim,
            ple_n_heads,
            ple_embd: ple_n_heads * ple_embd_per_layer,
            ssm_conv_channels,
            ssm_state_elems: ssm_state * ssm_state * ssm_v_heads,
            gqa_group: n_head / n_head_kv,
        })
    }
}

/// helper: recurrent flag with bounds safety (recurrent covers trunk layers)
fn arch_recurrent(recurrent: &[bool], il: usize) -> bool {
    recurrent.get(il).copied().unwrap_or(false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    const TRUNK: &str = "/media/dennis/storage/Models/LLMs/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf";

    fn trunk() -> Option<GgufFile> {
        let p = std::env::var("INFERRAM_GGUF").unwrap_or_else(|_| TRUNK.to_string());
        if !Path::new(&p).exists() {
            return None;
        }
        GgufFile::open(Path::new(&p)).ok()
    }

    #[test]
    fn parses_real_metadata() {
        let Some(g) = trunk() else { return };
        let a = Arch::from_gguf(&g).expect("arch");
        assert_eq!(a.block_count, 41);
        assert_eq!(a.n_layer, 40); // MTP blk.40 excluded
        assert_eq!(a.n_mtp, 1);
        assert_eq!(a.mtp_compress_ratio, 4);
        assert_eq!(a.n_embd, 2048);
        assert_eq!(a.vocab, 248320);
        assert_eq!(a.n_head, 16);
        assert_eq!(a.n_head_kv, 2);
        assert_eq!(a.head_dim, 256);
        assert_eq!(a.gqa_group, 8);
        assert_eq!(a.rope_sections, [11, 11, 10, 0]);
        assert_eq!(a.rope_dim_count, 64);
        assert!((a.rope_freq_base - 1e7).abs() < 1.0);
        assert_eq!(a.hc_count, 4);
        assert_eq!(a.hc_low_rank, 256);
        assert_eq!(a.hc_dim, 8192);
        assert_eq!(a.n_expert, 256);
        assert_eq!(a.n_expert_used, 8);
        assert_eq!(a.n_ff_exp, 512);
        assert_eq!(a.n_ff_shexp, 512);
        assert_eq!(a.ssm_state, 128);
        assert_eq!(a.ssm_k_heads, 16);
        assert_eq!(a.ssm_v_heads, 32);
        assert_eq!(a.ssm_inner, 4096);
        assert_eq!(a.ssm_conv_kernel, 4);
        assert_eq!(a.ssm_conv_channels, 8192);
        assert_eq!(a.ssm_state_elems, 128 * 128 * 32);
        // full attention every 4th layer: 3, 7, ..., 39
        let full: Vec<usize> = (0..a.n_layer).filter(|&i| !a.recurrent[i]).collect();
        assert_eq!(full, (3..40).step_by(4).collect::<Vec<_>>());
        assert_eq!(full.len(), 10);
        // QSA: ratio 4 on every full-attention layer, 0 on GDN layers
        assert_eq!(a.compress_ratios.len(), 40);
        for il in 0..40 {
            if a.recurrent[il] {
                assert_eq!(a.compress_ratios[il], 0, "layer {}", il);
            } else {
                assert_eq!(a.compress_ratios[il], 4, "layer {}", il);
            }
        }
        assert_eq!(a.indexer_n_heads, 4);
        assert_eq!(a.indexer_dim, 128);
        assert_eq!(a.indexer_top_k, 2048);
        // PLE on layer 1
        assert_eq!(a.ple_layers, vec![1]);
        assert_eq!(a.ple_ngram, 3);
        assert_eq!(a.ple_heads_per_ngram, 8);
        assert_eq!(a.ple_conv_kernel, 4);
        assert_eq!(a.ple_eos, 248044);
        assert_eq!(a.ple_image_tok, 248056);
        assert_eq!(a.ple_embd_per_layer, 128);
        assert_eq!(a.ple_n_heads, 16);
        assert_eq!(a.ple_embd, 2048);
        assert_eq!(a.ple_multipliers.len(), 3);
        assert_eq!(a.ple_offsets.len(), 16);
        assert_eq!(a.ple_vocab_sizes.len(), 16);
    }
}
