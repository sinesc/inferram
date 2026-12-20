//! Inferram - Qwen4-35B-A3B (qwen4exp) inference engine, CPU prototype.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use inferram::backend::BackendKind;
use inferram::gguf::{self, GgufFile};
use inferram::template::{self, ChatOpts, Message};
use inferram::tokenizer::Tokenizer;

fn parse_backend(value: Option<String>) -> Result<BackendKind, String> {
    match value {
        Some(s) => BackendKind::parse(&s).map_err(|e| e.0),
        None => Err("--backend expects 'cpu' or 'nvidia'".to_string()),
    }
}

fn main() -> ExitCode {
    #[cfg(all(feature = "nvidia", unix))]
    inferram::backend::nvidia::install_signal_cleanup();
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(|s| s.as_str()) {
        Some("gguf-info") => cmd_gguf_info(&args[1..]),
        Some("gguf-debug") => cmd_gguf_debug(&args[1..]),
        Some("dq-blocks") => cmd_dq_blocks(&args[1..]),
        Some("tokenize") => cmd_tokenize(&args[1..]),
        Some("forward") => cmd_forward(&args[1..]),
        Some("generate") => cmd_generate(&args[1..]),
        Some("serve") => cmd_serve(&args[1..]),
        _ => {
            eprintln!("inferram - Qwen4-35B-A3B inference engine (prototype)");
            eprintln!();
            eprintln!("usage:");
            eprintln!("  inferram gguf-info [--tensors] <file.gguf> [more.gguf ...]");
            eprintln!("  inferram gguf-debug <file.gguf> <key> [key ...]");
            eprintln!("  inferram dq-blocks <file.gguf> <tensor> <first_elem> <n_elems> <raw.bin> <f32.bin>");
            eprintln!("  inferram tokenize --weights <f.gguf> (--prompt TEXT | --messages JSON [--tools JSON]) [opts]");
            eprintln!("  inferram forward --weights <f.gguf> [--engram <f.gguf>] [--backend cpu|nvidia] (--tokens IDS | --prompt TEXT) [--ctx N] [--topk N] [--prefill-batch N] [--threads N]");
            eprintln!("  inferram generate --weights <f.gguf> [--engram <f.gguf>] [--backend cpu|nvidia] (--prompt TEXT | --messages JSON [--tools JSON]) [--max-tokens N] [--temp T] [--top-k K] [--top-p P] [--seed S] [--ctx N] [--prefill-batch N] [--threads N] [--spec N] [--quiet]");
            eprintln!("  inferram serve --weights <f.gguf> [--engram <f.gguf>] [--backend cpu|nvidia] [--host H] [--port P] [--ctx N] [--prefill-batch N] [--threads N] [--model NAME] [--no-prefix-cache] [--spec N] [--temp T] [--top-k K] [--top-p P] [--max-tokens N] [--enable-thinking B] [--effort L] [--preserve-thinking B]");
            eprintln!();
            eprintln!("commands:");
            eprintln!("  gguf-info   parse GGUF file(s), validate layout, print a summary");
            eprintln!("              (two files = cross-validate the trunk/engram shard pair;");
            eprintln!("               --tensors lists every tensor with its dtype)");
            eprintln!("  gguf-debug  print the raw parsed Value of metadata keys");
            eprintln!("  dq-blocks   dump raw bytes + dequantized f32 of an element range");
            eprintln!("              (debug/verification aid, see scripts/)");
            eprintln!("  tokenize    encode a prompt or a chat conversation to token ids");
            eprintln!("              (--messages/--tools take JSON; opts: --effort,");
            eprintln!("               --enable-thinking, --no-gen-prompt, --preserve-thinking,");
            eprintln!("               --parse-special, --ids-only, --show-string)");
            eprintln!(
                "  forward     run the model forward pass over token ids and print the top-k"
            );
            eprintln!("              logits of the last token (parity/debug aid; --tokens is a");
            eprintln!("              comma-separated id list, --prompt encodes plain text)");
            eprintln!("  generate    greedy/temperature/top-k/top-p generation loop; prints ids");
            eprintln!(
                "              (comma list) and the decoded completion (--quiet for text only);"
            );
            eprintln!(
                "              --prompt encodes plain text, --messages takes conversation JSON"
            );
            eprintln!("              with optional --tools, same options as tokenize");
            eprintln!("  serve       OpenAI-compatible HTTP server + embedded web UI at /");
            eprintln!("              (/v1/models, /v1/chat/completions, /v1/completions, /health)");
            eprintln!("              --temp/--top-k/--top-p/--max-tokens/--enable-thinking/");
            eprintln!("              --effort/--preserve-thinking set per-request defaults;");
            eprintln!("              a request that sends the field overrides them.");
            eprintln!();
            eprintln!("  --backend selects the compute backend (default cpu). The nvidia");
            eprintln!("  backend needs a build with --features nvidia and a CUDA GPU.");
            eprintln!("  One backend per process.");
            eprintln!("  --threads N caps the worker thread pool (default: physical cores).");
            eprintln!("  --vram-reserve-mib (nvidia only, default 512) leaves VRAM unallocated.");
            eprintln!("  --expert-profile FILE (nvidia only) loads/saves the routing-frequency");
            eprintln!("    profile that drives background expert prefill; a missing FILE is the");
            eprintln!("    normal first run and is not an error.");
            eprintln!("  --expert-prefill on|off (nvidia only, default on) streams profile-ranked");
            eprintln!("    experts into VRAM on the copy stream during decode.");
            eprintln!("  --kv-cache auto|fp16|int8 (nvidia only, default auto): fp16 for");
            eprintln!("    device-only sessions, int8 for host-backed sessions.");
            eprintln!("  --kv-resident N (nvidia only, default 32768, power of two): recent KV");
            eprintln!("    cells kept in a VRAM ring; full-context KV lives in pinned host RAM.");
            eprintln!(
                "  --spec N (nvidia only, default 0): MTP speculative drafts per round (1..8);"
            );
            eprintln!("    0 disables and loads no MTP drafter weights.");
            ExitCode::FAILURE
        }
    }
}

/// Clamp a requested context length to what the selected backend can actually
/// serve, and say so when the backend is the reason. Without this the limit only
/// surfaces as an error in the middle of a generation (the GPU backend's attention
/// kernels stop at `MAX_DENSE_CELLS` cached cells until QSA selection lands), which
/// looks to a user like the model running out of things to say.
fn effective_ctx(model: &dyn inferram::backend::Backend, want: usize) -> usize {
    match model.context_limit() {
        Some((limit, reason)) if want > limit => {
            eprintln!(
                "note: context capped at {} positions by the backend ({}); requested {}",
                limit, reason, want
            );
            limit
        }
        _ => want,
    }
}

/// tokenize --weights <f.gguf> (--prompt TEXT | --messages JSON [--tools JSON]) [opts]
fn cmd_tokenize(args: &[String]) -> ExitCode {
    let mut weights: Option<String> = None;
    let mut prompt: Option<String> = None;
    let mut messages_json: Option<String> = None;
    let mut tools_json: Option<String> = None;
    let mut effort: Option<String> = None;
    let mut enable_thinking: Option<bool> = None;
    let mut add_gen_prompt = true;
    let mut preserve_thinking: Option<bool> = None;
    let mut parse_special = false;
    let mut ids_only = false;
    let mut show_string = false;

    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        let next = |i: &mut usize| -> Option<String> {
            *i += 1;
            args.get(*i).cloned()
        };
        match a {
            "--weights" => weights = next(&mut i),
            "--prompt" => prompt = next(&mut i),
            "--messages" => messages_json = next(&mut i),
            "--tools" => tools_json = next(&mut i),
            "--effort" => effort = next(&mut i),
            "--enable-thinking" => {
                enable_thinking = Some(match next(&mut i).as_deref() {
                    Some("true") | Some("1") => true,
                    Some("false") | Some("0") => false,
                    _ => {
                        eprintln!("ERROR: --enable-thinking expects true/false");
                        return ExitCode::FAILURE;
                    }
                })
            }
            "--no-gen-prompt" => add_gen_prompt = false,
            "--preserve-thinking" => {
                preserve_thinking = Some(match next(&mut i).as_deref() {
                    Some("true") | Some("1") => true,
                    Some("false") | Some("0") => false,
                    _ => {
                        eprintln!("ERROR: --preserve-thinking expects true/false");
                        return ExitCode::FAILURE;
                    }
                })
            }
            "--parse-special" => parse_special = true,
            "--ids-only" => ids_only = true,
            "--show-string" => show_string = true,
            other => {
                eprintln!("ERROR: unknown option {}", other);
                return ExitCode::FAILURE;
            }
        }
        i += 1;
    }

    let weights = match weights {
        Some(w) => w,
        None => {
            eprintln!("ERROR: --weights <file.gguf> is required");
            return ExitCode::FAILURE;
        }
    };
    if prompt.is_some() == messages_json.is_some() {
        eprintln!("ERROR: give exactly one of --prompt or --messages");
        return ExitCode::FAILURE;
    }

    let g = match GgufFile::open(Path::new(&weights)) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("ERROR: {}", e);
            return ExitCode::FAILURE;
        }
    };
    let tok = match Tokenizer::from_gguf(&g) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("ERROR: tokenizer: {}", e);
            return ExitCode::FAILURE;
        }
    };

    let (text, ids) = if let Some(prompt) = &prompt {
        match tok.encode(prompt, parse_special) {
            Ok(ids) => (prompt.clone(), ids),
            Err(e) => {
                eprintln!("ERROR: {}", e);
                return ExitCode::FAILURE;
            }
        }
    } else {
        let msgs_v: serde_json::Value = serde_json::from_str(&messages_json.unwrap())
            .unwrap_or_else(|e| {
                eprintln!("ERROR: --messages is not valid JSON: {}", e);
                std::process::exit(2);
            });
        let tools_v: Option<serde_json::Value> = tools_json.as_ref().map(|t| {
            serde_json::from_str(t).unwrap_or_else(|e| {
                eprintln!("ERROR: --tools is not valid JSON: {}", e);
                std::process::exit(2);
            })
        });
        let msgs: Vec<Message> = match msgs_v.as_array() {
            Some(arr) => arr
                .iter()
                .map(Message::from_value)
                .collect::<Result<Vec<_>, _>>()
                .unwrap_or_else(|e| {
                    eprintln!("ERROR: {}", e);
                    std::process::exit(2);
                }),
            None => {
                eprintln!("ERROR: --messages must be a JSON array");
                return ExitCode::FAILURE;
            }
        };
        let tools: Option<Vec<serde_json::Value>> = tools_v
            .as_ref()
            .map(|v| v.as_array().cloned().unwrap_or_default());
        let opts = ChatOpts {
            add_generation_prompt: add_gen_prompt,
            enable_thinking,
            reasoning_effort: effort,
            preserve_thinking,
        };
        let segs = match template::build_segments(&msgs, tools.as_deref(), &opts) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("ERROR: {}", e);
                return ExitCode::FAILURE;
            }
        };
        let text = template::render_string(&segs);
        let ids = match template::to_tokens(&segs, &tok) {
            Ok(ids) => ids,
            Err(e) => {
                eprintln!("ERROR: {}", e);
                return ExitCode::FAILURE;
            }
        };
        (text, ids)
    };

    if ids_only {
        let s: Vec<String> = ids.iter().map(|id| id.to_string()).collect();
        println!("{}", s.join(","));
    } else {
        let ids_s: Vec<String> = ids.iter().map(|id| id.to_string()).collect();
        if show_string {
            println!("text: {}", text);
        }
        println!("n_ids: {}", ids.len());
        println!("ids: [{}]", ids_s.join(", "));
    }
    ExitCode::SUCCESS
}

/// forward --weights <f.gguf> [--engram <f.gguf>] (--tokens IDS | --prompt TEXT) [--ctx N] [--topk N]
fn cmd_forward(args: &[String]) -> ExitCode {
    let mut weights: Option<String> = None;
    let mut engram: Option<String> = None;
    let mut tokens_arg: Option<String> = None;
    let mut prompt: Option<String> = None;
    let mut ctx: usize = 16384;
    let mut prefill_batch: Option<usize> = None;
    let mut topk: usize = 10;
    let mut threads: Option<usize> = None;
    let mut backend_kind = BackendKind::Cpu;
    let mut vram_reserve_mib = inferram::backend::LoadOpts::default().vram_reserve_mib;
    let mut expert_profile = inferram::backend::LoadOpts::default().expert_profile;
    let mut expert_prefill = inferram::backend::LoadOpts::default().expert_prefill;
    let mut expert_host_arena = inferram::backend::LoadOpts::default().expert_host_arena;
    let mut kv_cache_opt = inferram::backend::LoadOpts::default().kv_cache;
    let mut kv_resident = inferram::backend::LoadOpts::default().kv_resident;

    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        let next = |i: &mut usize| -> Option<String> {
            *i += 1;
            args.get(*i).cloned()
        };
        match a {
            "--weights" => weights = next(&mut i),
            "--engram" => engram = next(&mut i),
            "--tokens" => tokens_arg = next(&mut i),
            "--prompt" => prompt = next(&mut i),
            "--ctx" => match next(&mut i).and_then(|s| s.parse().ok()) {
                Some(n) => ctx = n,
                None => {
                    eprintln!("ERROR: --ctx expects an integer");
                    return ExitCode::FAILURE;
                }
            },
            "--prefill-batch" => match next(&mut i).and_then(|s| s.parse().ok()) {
                Some(n) => prefill_batch = Some(n),
                None => {
                    eprintln!("ERROR: --prefill-batch expects an integer");
                    return ExitCode::FAILURE;
                }
            },
            "--backend" => match parse_backend(next(&mut i)) {
                Ok(k) => backend_kind = k,
                Err(e) => {
                    eprintln!("ERROR: {}", e);
                    return ExitCode::FAILURE;
                }
            },
            "--vram-reserve-mib" => match next(&mut i).and_then(|s| s.parse().ok()) {
                Some(n) => vram_reserve_mib = n,
                None => {
                    eprintln!("ERROR: --vram-reserve-mib expects an integer");
                    return ExitCode::FAILURE;
                }
            },
            "--expert-profile" => match next(&mut i) {
                Some(v) => expert_profile = Some(v),
                None => {
                    eprintln!("ERROR: --expert-profile expects a path");
                    return ExitCode::FAILURE;
                }
            },
            "--expert-prefill" => match next(&mut i).as_deref() {
                Some("on") | Some("1") => expert_prefill = true,
                Some("off") | Some("0") => expert_prefill = false,
                _ => {
                    eprintln!("ERROR: --expert-prefill expects on or off");
                    return ExitCode::FAILURE;
                }
            },
            "--expert-host-arena" => match next(&mut i).as_deref() {
                Some("auto") | Some("on") | Some("1") => expert_host_arena = true,
                Some("off") | Some("0") => expert_host_arena = false,
                _ => {
                    eprintln!("ERROR: --expert-host-arena expects auto or off");
                    return ExitCode::FAILURE;
                }
            },
            "--kv-cache" => {
                match next(&mut i).and_then(|s| inferram::backend::nvidia::kv::KvCache::parse(&s)) {
                    Some(v) => kv_cache_opt = v,
                    None => {
                        eprintln!("ERROR: --kv-cache expects auto, fp16 or int8");
                        return ExitCode::FAILURE;
                    }
                }
            }
            "--kv-resident" => match next(&mut i).and_then(|s| s.parse().ok()) {
                Some(n) => kv_resident = n,
                None => {
                    eprintln!("ERROR: --kv-resident expects a positive power-of-two integer");
                    return ExitCode::FAILURE;
                }
            },
            "--topk" => match next(&mut i).and_then(|s| s.parse().ok()) {
                Some(n) => topk = n,
                None => {
                    eprintln!("ERROR: --topk expects an integer");
                    return ExitCode::FAILURE;
                }
            },
            "--threads" => match next(&mut i).and_then(|s| s.parse().ok()) {
                Some(n) => threads = Some(n),
                None => {
                    eprintln!("ERROR: --threads expects an integer");
                    return ExitCode::FAILURE;
                }
            },
            _ => {
                eprintln!("forward: unknown argument {}", a);
                return ExitCode::FAILURE;
            }
        }
        i += 1;
    }

    let weights = match weights {
        Some(w) => w,
        None => {
            eprintln!("forward: --weights is required");
            return ExitCode::FAILURE;
        }
    };
    if tokens_arg.is_none() && prompt.is_none() {
        eprintln!("forward: --tokens or --prompt is required");
        return ExitCode::FAILURE;
    }
    if tokens_arg.is_some() && prompt.is_some() {
        eprintln!("forward: --tokens and --prompt are mutually exclusive");
        return ExitCode::FAILURE;
    }
    if let Some(n) = threads {
        inferram::pool::set_pool_size(n);
    }

    let mut model = match inferram::backend::load(
        backend_kind,
        Path::new(&weights),
        engram.as_deref().map(Path::new),
        &inferram::backend::LoadOpts {
            vram_reserve_mib,
            expert_profile: expert_profile.clone(),
            expert_prefill,
            expert_host_arena,
            kv_cache: kv_cache_opt,
            kv_resident,
            spec: 0,
        },
    ) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("ERROR: {}", e);
            return ExitCode::FAILURE;
        }
    };
    if let Some(n) = prefill_batch {
        model.set_prefill_batch(n);
    }
    let ctx = effective_ctx(&*model, ctx);

    // token ids
    let ids: Vec<u32> = if let Some(t) = tokens_arg {
        let mut v = Vec::new();
        for part in t.split(',') {
            let part = part.trim();
            if part.is_empty() {
                continue;
            }
            match part.parse::<u32>() {
                Ok(id) => v.push(id),
                Err(_) => {
                    eprintln!("ERROR: bad token id '{}'", part);
                    return ExitCode::FAILURE;
                }
            }
        }
        v
    } else {
        // encode plain text with the trunk's tokenizer (specials allowed)
        let g = match GgufFile::open(Path::new(&weights)) {
            Ok(g) => g,
            Err(e) => {
                eprintln!("ERROR: {}", e);
                return ExitCode::FAILURE;
            }
        };
        let tok = match Tokenizer::from_gguf(&g) {
            Ok(t) => t,
            Err(e) => {
                eprintln!("ERROR: tokenizer: {}", e);
                return ExitCode::FAILURE;
            }
        };
        match tok.encode(&prompt.clone().unwrap(), true) {
            Ok(ids) => ids,
            Err(e) => {
                eprintln!("ERROR: encode: {}", e);
                return ExitCode::FAILURE;
            }
        }
    };
    if ids.is_empty() {
        eprintln!("ERROR: no tokens to run");
        return ExitCode::FAILURE;
    }

    let mut sess = match model.new_session(ctx) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("ERROR: {}", e);
            return ExitCode::FAILURE;
        }
    };

    let t0 = std::time::Instant::now();
    let logits = match model.forward(sess.as_mut(), &ids) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("ERROR: {}", e);
            return ExitCode::FAILURE;
        }
    };
    let elapsed = t0.elapsed();

    // top-k logits
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.sort_by(|&x, &y| {
        logits[y]
            .partial_cmp(&logits[x])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    idx.truncate(topk.min(logits.len()));

    println!(
        "tokens: {}  time: {:.2}s  ({:.2} tok/s)",
        ids.len(),
        elapsed.as_secs_f64(),
        ids.len() as f64 / elapsed.as_secs_f64().max(1e-9)
    );
    println!("top-{} logits:", idx.len());
    for &id in &idx {
        println!("  {:>7}  {:.6}", id, logits[id]);
    }
    ExitCode::SUCCESS
}

/// generate --weights W [--engram E] (--prompt P | --messages JSON [--tools J]) [sampling opts]
fn cmd_generate(args: &[String]) -> ExitCode {
    let mut weights: Option<String> = None;
    let mut engram: Option<String> = None;
    let mut prompt: Option<String> = None;
    let mut tokens_arg: Option<String> = None;
    let mut messages_json: Option<String> = None;
    let mut tools_json: Option<String> = None;
    let mut effort: Option<String> = None;
    let mut enable_thinking: Option<bool> = None;
    let mut no_gen_prompt = false;
    let mut preserve_thinking: Option<bool> = None;
    let mut parse_special = false;
    let mut max_tokens: usize = 64;
    let mut temp: f32 = 0.0;
    let mut top_k: usize = 0;
    let mut top_p: f32 = 1.0;
    let mut seed: u64 = 0;
    let mut ctx: usize = 16384;
    let mut prefill_batch: Option<usize> = None;
    let mut quiet = false;
    let mut threads: Option<usize> = None;
    let mut backend_kind = BackendKind::Cpu;
    let mut vram_reserve_mib = inferram::backend::LoadOpts::default().vram_reserve_mib;
    let mut expert_profile = inferram::backend::LoadOpts::default().expert_profile;
    let mut expert_prefill = inferram::backend::LoadOpts::default().expert_prefill;
    let mut expert_host_arena = inferram::backend::LoadOpts::default().expert_host_arena;
    let mut kv_cache_opt = inferram::backend::LoadOpts::default().kv_cache;
    let mut kv_resident = inferram::backend::LoadOpts::default().kv_resident;
    let mut spec: usize = inferram::backend::LoadOpts::default().spec;

    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        let next = |i: &mut usize| -> Option<String> {
            *i += 1;
            args.get(*i).cloned()
        };
        match a {
            "--weights" => weights = next(&mut i),
            "--engram" => engram = next(&mut i),
            "--prompt" => prompt = next(&mut i),
            "--tokens" => tokens_arg = next(&mut i),
            "--messages" => messages_json = next(&mut i),
            "--tools" => tools_json = next(&mut i),
            "--effort" => effort = next(&mut i),
            "--enable-thinking" => {
                enable_thinking = Some(match next(&mut i).as_deref() {
                    Some("true") | Some("1") => true,
                    Some("false") | Some("0") => false,
                    _ => {
                        eprintln!("ERROR: --enable-thinking expects true/false");
                        return ExitCode::FAILURE;
                    }
                })
            }
            "--no-gen-prompt" => no_gen_prompt = true,
            "--preserve-thinking" => {
                preserve_thinking = Some(match next(&mut i).as_deref() {
                    Some("true") | Some("1") => true,
                    Some("false") | Some("0") => false,
                    _ => {
                        eprintln!("ERROR: --preserve-thinking expects true/false");
                        return ExitCode::FAILURE;
                    }
                })
            }
            "--parse-special" => parse_special = true,
            "--max-tokens" => match next(&mut i).and_then(|s| s.parse().ok()) {
                Some(n) => max_tokens = n,
                None => {
                    eprintln!("ERROR: --max-tokens expects an integer");
                    return ExitCode::FAILURE;
                }
            },
            "--temp" => match next(&mut i).and_then(|s| s.parse().ok()) {
                Some(t) => temp = t,
                None => {
                    eprintln!("ERROR: --temp expects a float");
                    return ExitCode::FAILURE;
                }
            },
            "--top-k" => match next(&mut i).and_then(|s| s.parse().ok()) {
                Some(k) => top_k = k,
                None => {
                    eprintln!("ERROR: --top-k expects an integer");
                    return ExitCode::FAILURE;
                }
            },
            "--top-p" => match next(&mut i).and_then(|s| s.parse().ok()) {
                Some(p) => top_p = p,
                None => {
                    eprintln!("ERROR: --top-p expects a float");
                    return ExitCode::FAILURE;
                }
            },
            "--seed" => match next(&mut i).and_then(|s| s.parse().ok()) {
                Some(s) => seed = s,
                None => {
                    eprintln!("ERROR: --seed expects an integer");
                    return ExitCode::FAILURE;
                }
            },
            "--ctx" => match next(&mut i).and_then(|s| s.parse().ok()) {
                Some(n) => ctx = n,
                None => {
                    eprintln!("ERROR: --ctx expects an integer");
                    return ExitCode::FAILURE;
                }
            },
            "--prefill-batch" => match next(&mut i).and_then(|s| s.parse().ok()) {
                Some(n) => prefill_batch = Some(n),
                None => {
                    eprintln!("ERROR: --prefill-batch expects an integer");
                    return ExitCode::FAILURE;
                }
            },
            "--backend" => match parse_backend(next(&mut i)) {
                Ok(k) => backend_kind = k,
                Err(e) => {
                    eprintln!("ERROR: {}", e);
                    return ExitCode::FAILURE;
                }
            },
            "--vram-reserve-mib" => match next(&mut i).and_then(|s| s.parse().ok()) {
                Some(n) => vram_reserve_mib = n,
                None => {
                    eprintln!("ERROR: --vram-reserve-mib expects an integer");
                    return ExitCode::FAILURE;
                }
            },
            "--expert-profile" => match next(&mut i) {
                Some(v) => expert_profile = Some(v),
                None => {
                    eprintln!("ERROR: --expert-profile expects a path");
                    return ExitCode::FAILURE;
                }
            },
            "--expert-prefill" => match next(&mut i).as_deref() {
                Some("on") | Some("1") => expert_prefill = true,
                Some("off") | Some("0") => expert_prefill = false,
                _ => {
                    eprintln!("ERROR: --expert-prefill expects on or off");
                    return ExitCode::FAILURE;
                }
            },
            "--expert-host-arena" => match next(&mut i).as_deref() {
                Some("auto") | Some("on") | Some("1") => expert_host_arena = true,
                Some("off") | Some("0") => expert_host_arena = false,
                _ => {
                    eprintln!("ERROR: --expert-host-arena expects auto or off");
                    return ExitCode::FAILURE;
                }
            },
            "--kv-cache" => {
                match next(&mut i).and_then(|s| inferram::backend::nvidia::kv::KvCache::parse(&s)) {
                    Some(v) => kv_cache_opt = v,
                    None => {
                        eprintln!("ERROR: --kv-cache expects auto, fp16 or int8");
                        return ExitCode::FAILURE;
                    }
                }
            }
            "--kv-resident" => match next(&mut i).and_then(|s| s.parse().ok()) {
                Some(n) => kv_resident = n,
                None => {
                    eprintln!("ERROR: --kv-resident expects a positive power-of-two integer");
                    return ExitCode::FAILURE;
                }
            },
            "--spec" => match next(&mut i).and_then(|s| s.parse().ok()) {
                Some(n) => spec = n,
                None => {
                    eprintln!("ERROR: --spec expects an integer (0..8)");
                    return ExitCode::FAILURE;
                }
            },
            "--threads" => match next(&mut i).and_then(|s| s.parse().ok()) {
                Some(n) => threads = Some(n),
                None => {
                    eprintln!("ERROR: --threads expects an integer");
                    return ExitCode::FAILURE;
                }
            },
            "--quiet" => quiet = true,
            _ => {
                eprintln!("generate: unknown argument {}", a);
                return ExitCode::FAILURE;
            }
        }
        i += 1;
    }

    let weights = match weights {
        Some(w) => w,
        None => {
            eprintln!("generate: --weights is required");
            return ExitCode::FAILURE;
        }
    };
    let n_inputs = [
        prompt.is_some(),
        tokens_arg.is_some(),
        messages_json.is_some(),
    ]
    .iter()
    .filter(|x| **x)
    .count();
    if n_inputs == 0 {
        eprintln!("generate: one of --prompt, --tokens or --messages is required");
        return ExitCode::FAILURE;
    }
    if n_inputs > 1 {
        eprintln!("generate: --prompt, --tokens and --messages are mutually exclusive");
        return ExitCode::FAILURE;
    }
    if parse_special && (prompt.is_some() || messages_json.is_some()) {
        eprintln!("generate: --parse-special applies to --messages content; it has no effect with --prompt");
    }
    if let Some(n) = threads {
        inferram::pool::set_pool_size(n);
    }

    let mut model = match inferram::backend::load(
        backend_kind,
        Path::new(&weights),
        engram.as_deref().map(Path::new),
        &inferram::backend::LoadOpts {
            vram_reserve_mib,
            expert_profile: expert_profile.clone(),
            expert_prefill,
            expert_host_arena,
            kv_cache: kv_cache_opt,
            kv_resident,
            spec,
        },
    ) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("ERROR: {}", e);
            return ExitCode::FAILURE;
        }
    };
    if let Some(n) = prefill_batch {
        model.set_prefill_batch(n);
    }
    let ctx = effective_ctx(&*model, ctx);
    let arch = model.arch().clone();
    let vocab = arch.vocab;

    // one tokenizer for the input encoding, the stop ids and the final decode
    let g = match GgufFile::open(Path::new(&weights)) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("ERROR: {}", e);
            return ExitCode::FAILURE;
        }
    };
    let tok = match Tokenizer::from_gguf(&g) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("ERROR: tokenizer: {}", e);
            return ExitCode::FAILURE;
        }
    };

    // tokenize the input
    let ids: Vec<u32> = if let Some(t) = tokens_arg {
        // raw id list (parity tooling): commas or whitespace separated
        let mut v = Vec::new();
        for part in t.split([',', ' ', '\t', '\n']).filter(|s| !s.is_empty()) {
            match part.parse::<u32>() {
                Ok(id) => v.push(id),
                Err(_) => {
                    eprintln!("ERROR: bad token id '{}'", part);
                    return ExitCode::FAILURE;
                }
            }
        }
        v
    } else if let Some(mj) = messages_json {
        let msgs_v: serde_json::Value = match serde_json::from_str(&mj) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("ERROR: --messages is not valid JSON: {}", e);
                return ExitCode::FAILURE;
            }
        };
        let msgs: Vec<template::Message> = match msgs_v.as_array() {
            Some(arr) => match arr
                .iter()
                .map(template::Message::from_value)
                .collect::<Result<Vec<_>, _>>()
            {
                Ok(m) => m,
                Err(e) => {
                    eprintln!("ERROR: --messages: {}", e);
                    return ExitCode::FAILURE;
                }
            },
            None => {
                eprintln!("ERROR: --messages must be a JSON array");
                return ExitCode::FAILURE;
            }
        };
        let tools: Option<Vec<serde_json::Value>> = match &tools_json {
            Some(tj) => match serde_json::from_str::<serde_json::Value>(tj) {
                Ok(v) => Some(v.as_array().cloned().unwrap_or_default()),
                Err(e) => {
                    eprintln!("ERROR: --tools is not valid JSON: {}", e);
                    return ExitCode::FAILURE;
                }
            },
            None => None,
        };
        let opts = template::ChatOpts {
            add_generation_prompt: !no_gen_prompt,
            enable_thinking,
            reasoning_effort: effort,
            preserve_thinking,
        };
        let segs = match template::build_segments(&msgs, tools.as_deref(), &opts) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("ERROR: template: {}", e);
                return ExitCode::FAILURE;
            }
        };
        match template::to_tokens(&segs, &tok) {
            Ok(ids) => ids,
            Err(e) => {
                eprintln!("ERROR: encode: {}", e);
                return ExitCode::FAILURE;
            }
        }
    } else {
        match tok.encode(&prompt.clone().unwrap(), true) {
            Ok(ids) => ids,
            Err(e) => {
                eprintln!("ERROR: encode: {}", e);
                return ExitCode::FAILURE;
            }
        }
    };
    if ids.is_empty() {
        eprintln!("ERROR: no input tokens");
        return ExitCode::FAILURE;
    }
    if ids.len() + 1 > ctx {
        eprintln!(
            "ERROR: prompt of {} tokens leaves no room in --ctx {} (need prompt + >=1 new token)",
            ids.len(),
            ctx
        );
        return ExitCode::FAILURE;
    }

    // generation loop
    let mut sess = match model.new_session(ctx) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("ERROR: {}", e);
            return ExitCode::FAILURE;
        }
    };
    let mut rng = inferram::sampler::SplitMix64::new(seed);
    // stop tokens: the artifact's eos (im_end) + pad ids. The sampler leaves
    // them samplable - this loop is what turns them into a stop.
    let stop_ids = tok.stop_ids();

    let logits = match model.forward(sess.as_mut(), &ids) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("ERROR: {}", e);
            return ExitCode::FAILURE;
        }
    };

    let mut generated: Vec<u32> = Vec::new();
    // same detokenization the server streams with: specials dropped, characters
    // never cut, think blocks kept apart from the answer
    let start_in_think = tok
        .token_id(inferram::template::THINK_O)
        .is_some_and(|t| ids.last().copied() == Some(t));
    let mut ans = inferram::template::AnswerStream::new(&tok, start_in_think);
    let mut finish = "length";
    let mut cur_logits = logits;
    let t0 = std::time::Instant::now();
    if model.spec_drafts_max() > 0 {
        let pending_opt =
            inferram::sampler::sample_step(&cur_logits, temp, top_k, top_p, &mut rng, &stop_ids);
        if pending_opt.is_none() {
            finish = "stop";
        }
        if let Some(pending) = pending_opt {
            generated.push(pending);
            let _ = ans.push(pending);
            let mut pending_tok = pending;
            while generated.len() < max_tokens {
                let remain = max_tokens - generated.len();
                let round = match inferram::spec::spec_round(
                    &*model,
                    sess.as_mut(),
                    pending_tok,
                    model.spec_drafts_max(),
                    temp,
                    top_k,
                    top_p,
                    &mut rng,
                    &stop_ids,
                    remain,
                    |tok| {
                        generated.push(tok);
                        let _ = ans.push(tok);
                        generated.len() < max_tokens
                    },
                ) {
                    Ok(r) => r,
                    Err(e) => {
                        eprintln!("ERROR: {}", e);
                        return ExitCode::FAILURE;
                    }
                };
                if round.stopped {
                    if round.stop_token {
                        finish = "stop";
                    }
                    break;
                }
                pending_tok = match round.next_pending {
                    Some(t) => t,
                    None => break,
                };
            }
        }
    } else {
        loop {
            if generated.len() >= max_tokens {
                break;
            }
            let next = match inferram::sampler::sample_step(
                &cur_logits,
                temp,
                top_k,
                top_p,
                &mut rng,
                &stop_ids,
            ) {
                Some(t) => t,
                // stop token (greedy argmax or sampled) or nothing samplable
                None => {
                    finish = "stop";
                    break;
                }
            };
            generated.push(next);
            let _ = ans.push(next);
            if generated.len() >= max_tokens {
                break;
            }
            // decode step on a single-token slice
            match model.forward(sess.as_mut(), &[next]) {
                Ok(l) => cur_logits = l,
                Err(e) => {
                    eprintln!("ERROR: {}", e);
                    return ExitCode::FAILURE;
                }
            }
        }
    }
    let _ = ans.finish();
    let calls = ans.take_calls();
    let dt = t0.elapsed().as_secs_f64();
    let text = ans.content().to_string();
    let reasoning = ans.reasoning().to_string();

    if !quiet {
        let s: Vec<String> = generated.iter().map(|id| id.to_string()).collect();
        println!("ids: [{}]", s.join(", "));
    }
    if !reasoning.is_empty() {
        println!("reasoning: {}", reasoning);
    }
    println!("text: {}", text);
    for c in &calls {
        println!(
            "tool_call: {} {}",
            c.name,
            inferram::template::py_json(&c.arguments)
        );
    }
    eprintln!(
        "generated {} tokens in {:.2}s ({:.2} tok/s), finished: {}, vocab {}",
        generated.len(),
        dt,
        generated.len() as f64 / dt.max(1e-9),
        finish,
        vocab
    );
    if std::env::var("INFERRAM_PHASES").ok().as_deref() == Some("1") {
        eprintln!(
            "phase breakdown:\n{}",
            inferram::backend::cpu::model::phase_report()
        );
    }
    if let Err(e) = model.persist() {
        eprintln!("WARNING: could not save expert profile: {e}");
    }
    if std::env::var("INFERRAM_STATS").ok().as_deref() == Some("1") {
        if let Some(lines) = model.stats_lines() {
            for l in lines {
                eprintln!("stats: {l}");
            }
        }
        if let Some(l) = model.spec_stats(sess.as_ref()) {
            eprintln!("stats: {l}");
        }
    }
    if std::env::var("INFERRAM_ATTN_PHASES").ok().as_deref() == Some("1") {
        eprintln!(
            "attention breakdown:\n{}",
            inferram::backend::cpu::model::attn_phase_report()
        );
    }
    if std::env::var("INFERRAM_MOE_PHASES").ok().as_deref() == Some("1") {
        eprintln!(
            "moe breakdown:\n{}",
            inferram::backend::cpu::model::moe_phase_report()
        );
    }
    ExitCode::SUCCESS
}

/// serve --weights W [--engram E] [--host H] [--port P] [--ctx N] [--model NAME]
fn cmd_serve(args: &[String]) -> ExitCode {
    let mut weights: Option<String> = None;
    let mut engram: Option<String> = None;
    let mut host = "127.0.0.1".to_string();
    let mut port: u16 = 8080;
    let mut ctx: usize = 16384;
    let mut prefill_batch: Option<usize> = None;
    let mut backend_kind = BackendKind::Cpu;
    let mut vram_reserve_mib = inferram::backend::LoadOpts::default().vram_reserve_mib;
    let mut expert_profile = inferram::backend::LoadOpts::default().expert_profile;
    let mut expert_prefill = inferram::backend::LoadOpts::default().expert_prefill;
    let mut expert_host_arena = inferram::backend::LoadOpts::default().expert_host_arena;
    let mut kv_cache_opt = inferram::backend::LoadOpts::default().kv_cache;
    let mut kv_resident = inferram::backend::LoadOpts::default().kv_resident;
    let mut spec: usize = inferram::backend::LoadOpts::default().spec;
    let mut model_name = "qwen4-35b-a3b-ud-q4_k_m".to_string();
    let mut threads: Option<usize> = None;
    let mut prefix_cache = true;
    // sampling/thinking defaults (per-request fields override these)
    let mut temp: f32 = 0.0;
    let mut top_k: usize = 0;
    let mut top_p: f32 = 1.0;
    let mut max_tokens: usize = 32768;
    let mut enable_thinking: Option<bool> = None;
    let mut effort: Option<String> = None;
    let mut preserve_thinking: Option<bool> = None;
    // no CLI flag for the seed: a launch-wide default is a reproducibility hook
    let seed: u64 = std::env::var("INFERRAM_SEED")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);

    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        let next = |i: &mut usize| -> Option<String> {
            *i += 1;
            args.get(*i).cloned()
        };
        match a {
            "--weights" => weights = next(&mut i),
            "--engram" => engram = next(&mut i),
            "--host" => host = next(&mut i).unwrap_or_else(|| host.clone()),
            "--port" => match next(&mut i).and_then(|s| s.parse().ok()) {
                Some(p) => port = p,
                None => {
                    eprintln!("ERROR: --port expects an integer");
                    return ExitCode::FAILURE;
                }
            },
            "--ctx" => match next(&mut i).and_then(|s| s.parse().ok()) {
                Some(n) => ctx = n,
                None => {
                    eprintln!("ERROR: --ctx expects an integer");
                    return ExitCode::FAILURE;
                }
            },
            "--prefill-batch" => match next(&mut i).and_then(|s| s.parse().ok()) {
                Some(n) => prefill_batch = Some(n),
                None => {
                    eprintln!("ERROR: --prefill-batch expects an integer");
                    return ExitCode::FAILURE;
                }
            },
            "--backend" => match parse_backend(next(&mut i)) {
                Ok(k) => backend_kind = k,
                Err(e) => {
                    eprintln!("ERROR: {}", e);
                    return ExitCode::FAILURE;
                }
            },
            "--vram-reserve-mib" => match next(&mut i).and_then(|s| s.parse().ok()) {
                Some(n) => vram_reserve_mib = n,
                None => {
                    eprintln!("ERROR: --vram-reserve-mib expects an integer");
                    return ExitCode::FAILURE;
                }
            },
            "--expert-profile" => match next(&mut i) {
                Some(v) => expert_profile = Some(v),
                None => {
                    eprintln!("ERROR: --expert-profile expects a path");
                    return ExitCode::FAILURE;
                }
            },
            "--expert-prefill" => match next(&mut i).as_deref() {
                Some("on") | Some("1") => expert_prefill = true,
                Some("off") | Some("0") => expert_prefill = false,
                _ => {
                    eprintln!("ERROR: --expert-prefill expects on or off");
                    return ExitCode::FAILURE;
                }
            },
            "--expert-host-arena" => match next(&mut i).as_deref() {
                Some("auto") | Some("on") | Some("1") => expert_host_arena = true,
                Some("off") | Some("0") => expert_host_arena = false,
                _ => {
                    eprintln!("ERROR: --expert-host-arena expects auto or off");
                    return ExitCode::FAILURE;
                }
            },
            "--kv-cache" => {
                match next(&mut i).and_then(|s| inferram::backend::nvidia::kv::KvCache::parse(&s)) {
                    Some(v) => kv_cache_opt = v,
                    None => {
                        eprintln!("ERROR: --kv-cache expects auto, fp16 or int8");
                        return ExitCode::FAILURE;
                    }
                }
            }
            "--kv-resident" => match next(&mut i).and_then(|s| s.parse().ok()) {
                Some(n) => kv_resident = n,
                None => {
                    eprintln!("ERROR: --kv-resident expects a positive power-of-two integer");
                    return ExitCode::FAILURE;
                }
            },
            "--spec" => match next(&mut i).and_then(|s| s.parse().ok()) {
                Some(n) => spec = n,
                None => {
                    eprintln!("ERROR: --spec expects an integer (0..8)");
                    return ExitCode::FAILURE;
                }
            },
            "--model" => model_name = next(&mut i).unwrap_or_else(|| model_name.clone()),
            "--threads" => match next(&mut i).and_then(|s| s.parse().ok()) {
                Some(n) => threads = Some(n),
                None => {
                    eprintln!("ERROR: --threads expects an integer");
                    return ExitCode::FAILURE;
                }
            },
            "--no-prefix-cache" => prefix_cache = false,
            "--temp" => match next(&mut i).and_then(|s| s.parse().ok()) {
                Some(t) => temp = t,
                None => {
                    eprintln!("ERROR: --temp expects a float");
                    return ExitCode::FAILURE;
                }
            },
            "--top-k" => match next(&mut i).and_then(|s| s.parse().ok()) {
                Some(k) => top_k = k,
                None => {
                    eprintln!("ERROR: --top-k expects an integer");
                    return ExitCode::FAILURE;
                }
            },
            "--top-p" => match next(&mut i).and_then(|s| s.parse().ok()) {
                Some(p) => top_p = p,
                None => {
                    eprintln!("ERROR: --top-p expects a float");
                    return ExitCode::FAILURE;
                }
            },
            "--max-tokens" => match next(&mut i).and_then(|s| s.parse().ok()) {
                Some(n) => max_tokens = n,
                None => {
                    eprintln!("ERROR: --max-tokens expects an integer");
                    return ExitCode::FAILURE;
                }
            },
            "--enable-thinking" => {
                enable_thinking = Some(match next(&mut i).as_deref() {
                    Some("true") | Some("1") => true,
                    Some("false") | Some("0") => false,
                    _ => {
                        eprintln!("ERROR: --enable-thinking expects true/false");
                        return ExitCode::FAILURE;
                    }
                })
            }
            "--effort" => effort = next(&mut i),
            "--preserve-thinking" => {
                preserve_thinking = Some(match next(&mut i).as_deref() {
                    Some("true") | Some("1") => true,
                    Some("false") | Some("0") => false,
                    _ => {
                        eprintln!("ERROR: --preserve-thinking expects true/false");
                        return ExitCode::FAILURE;
                    }
                })
            }
            _ => {
                eprintln!("serve: unknown argument {}", a);
                return ExitCode::FAILURE;
            }
        }
        i += 1;
    }

    let weights = match weights {
        Some(w) => w,
        None => {
            eprintln!("serve: --weights is required");
            return ExitCode::FAILURE;
        }
    };
    // a bad default persists for every request, so reject it at launch
    if temp.is_nan() || temp < 0.0 {
        eprintln!("serve: --temp must be >= 0 (0 = greedy)");
        return ExitCode::FAILURE;
    }
    if !(0.0..=1.0).contains(&top_p) {
        eprintln!("serve: --top-p must be between 0 and 1");
        return ExitCode::FAILURE;
    }
    if max_tokens == 0 {
        eprintln!("serve: --max-tokens must be >= 1");
        return ExitCode::FAILURE;
    }
    if let Err(e) =
        inferram::template::normalize_thinking_controls(enable_thinking, effort.as_deref())
    {
        eprintln!("serve: {}", e);
        return ExitCode::FAILURE;
    }
    if let Some(n) = threads {
        inferram::pool::set_pool_size(n);
    }

    let mut model = match inferram::backend::load(
        backend_kind,
        Path::new(&weights),
        engram.as_deref().map(Path::new),
        &inferram::backend::LoadOpts {
            vram_reserve_mib,
            expert_profile: expert_profile.clone(),
            expert_prefill,
            expert_host_arena,
            kv_cache: kv_cache_opt,
            kv_resident,
            spec,
        },
    ) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("ERROR: {}", e);
            return ExitCode::FAILURE;
        }
    };
    if let Some(n) = prefill_batch {
        model.set_prefill_batch(n);
    }
    let ctx = effective_ctx(&*model, ctx);

    let g = match GgufFile::open(Path::new(&weights)) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("ERROR: {}", e);
            return ExitCode::FAILURE;
        }
    };
    let tok = match Tokenizer::from_gguf(&g) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("ERROR: tokenizer: {}", e);
            return ExitCode::FAILURE;
        }
    };

    let cfg = inferram::server::ServerConfig {
        host,
        port,
        model_name,
        ctx,
        max_tokens_default: max_tokens,
        prefix_cache,
        temperature: temp,
        top_k,
        top_p,
        seed,
        enable_thinking,
        reasoning_effort: effort,
        preserve_thinking,
    };
    if let Err(e) = inferram::server::run(cfg, model, tok) {
        eprintln!("ERROR: server: {}", e);
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}

fn cmd_gguf_debug(args: &[String]) -> ExitCode {
    if args.len() < 2 {
        eprintln!("gguf-debug: expected <file.gguf> <key> [key ...]");
        return ExitCode::FAILURE;
    }
    let g = match GgufFile::open(Path::new(&args[0])) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("ERROR: {}", e);
            return ExitCode::FAILURE;
        }
    };
    for key in &args[1..] {
        match g.meta().get(key) {
            Some(v) => println!("{} = {:#?}", key, v),
            None => println!("{} = <absent>", key),
        }
    }
    ExitCode::SUCCESS
}

fn cmd_gguf_info(args: &[String]) -> ExitCode {
    let mut list_tensors = false;
    let files: Vec<String> = args
        .iter()
        .filter(|a| {
            if a.as_str() == "--tensors" {
                list_tensors = true;
                false
            } else {
                true
            }
        })
        .cloned()
        .collect();
    if files.is_empty() {
        eprintln!("gguf-info: expected at least one GGUF file");
        return ExitCode::FAILURE;
    }
    let paths: Vec<PathBuf> = files.iter().map(PathBuf::from).collect();

    // With two files, cross-validate the model pair first.
    if paths.len() == 2 {
        match gguf::open_model_pair(&paths[0], &paths[1]) {
            Ok(_) => println!("pair validation: OK (trunk + engram shards consistent)\n"),
            Err(e) => {
                eprintln!("pair validation: FAILED: {}", e);
                return ExitCode::FAILURE;
            }
        }
    }

    let mut failed = false;
    for p in &paths {
        if let Err(e) = info_one(p, list_tensors) {
            eprintln!("{}: ERROR: {}", p.display(), e);
            failed = true;
        }
    }
    if failed {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    }
}

fn info_one(path: &Path, list_tensors: bool) -> Result<(), gguf::GgufError> {
    let g = GgufFile::open(path)?;

    println!("file: {}", path.display());
    println!(
        "  version {}  alignment {}  data_start {}  size {}",
        g.version(),
        g.alignment(),
        g.data_start(),
        g.file_size()
    );
    println!(
        "  tensors {}  metadata {}",
        g.tensors().len(),
        g.meta().len()
    );
    if let Some(arch) = g.meta().get_str("general.architecture") {
        println!(
            "  arch: {}  name: {}",
            arch,
            g.meta().get_str("general.name").unwrap_or("?")
        );
    }

    match g.validate_layout() {
        Ok(()) => println!("  layout: OK (all tensor payloads fit, brackets consistent)"),
        Err(e) => println!("  layout: FAILED: {}", e),
    }

    println!("  metadata:");
    for k in g.meta().keys() {
        let v = g.meta().get(k).unwrap();
        let s = format_value(v);
        println!("    {} = {}", k, truncate(&s, 110));
    }

    // Tensor type histogram + element totals.
    let mut by_type: BTreeMap<u32, (usize, u64)> = BTreeMap::new();
    let mut total_bytes: u64 = 0;
    for t in g.tensors() {
        let (n, bytes) = by_type.entry(t.dtype).or_default();
        *n += 1;
        *bytes += t.elements();
        if let Some(b) = t.byte_size() {
            total_bytes += b;
        }
    }
    println!("  tensor types:");
    for (dt, (n, elems)) in &by_type {
        println!(
            "    {:6} (id {:3})  {:5} tensors  {:>15} elements",
            gguf::type_name(*dt),
            dt,
            n,
            elems
        );
    }
    println!("  payload bytes: {}", total_bytes);

    let show = if list_tensors { g.tensors().len() } else { 5 };
    println!("  {} tensors:", if list_tensors { "all" } else { "first" });
    for t in g.tensors().iter().take(show) {
        println!(
            "    {:6} (id {:3}) {:<44} {:?} off={}",
            gguf::type_name(t.dtype),
            t.dtype,
            t.name,
            t.dims,
            t.offset
        );
    }
    println!();
    Ok(())
}

/// dq-blocks <file.gguf> <tensor> <first_elem> <n_elems> <raw_out.bin> <f32_out.bin>
///
/// Dumps the raw payload bytes of an element range (block-aligned) and the
/// dequantized f32 values, for cross-checking against the C++ reference.
fn cmd_dq_blocks(args: &[String]) -> ExitCode {
    if args.len() != 6 {
        eprintln!(
            "dq-blocks: expected <file.gguf> <tensor> <first_elem> <n_elems> <raw.bin> <f32.bin>"
        );
        return ExitCode::FAILURE;
    }
    let g = match GgufFile::open(Path::new(&args[0])) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("ERROR: {}", e);
            return ExitCode::FAILURE;
        }
    };
    let tensor = match g.tensor(&args[1]) {
        Some(t) => t,
        None => {
            eprintln!("ERROR: tensor '{}' not found", args[1]);
            return ExitCode::FAILURE;
        }
    };
    let first: usize = args[2].parse().unwrap_or_else(|_| {
        eprintln!("ERROR: first_elem must be an integer");
        std::process::exit(2);
    });
    let n: usize = args[3].parse().unwrap_or_else(|_| {
        eprintln!("ERROR: n_elems must be an integer");
        std::process::exit(2);
    });
    let (elems, bytes) = match gguf::block_geometry(tensor.dtype) {
        Some(v) => v,
        None => {
            eprintln!("ERROR: unknown dtype {}", tensor.dtype);
            return ExitCode::FAILURE;
        }
    };
    // elementwise types have 1 elem / 2-4 bytes; block types need block alignment
    let align = elems as usize;
    if !first.is_multiple_of(align) || !n.is_multiple_of(align) {
        eprintln!(
            "ERROR: first_elem/n_elems must be multiples of the block size ({})",
            align
        );
        return ExitCode::FAILURE;
    }
    // offset relative to the tensor's payload start; tensor_data_range adds
    // data_start + tensor.offset itself
    let start_byte = first as u64 / elems as u64 * bytes as u64;
    let len = n as u64 / elems as u64 * bytes as u64;
    let data = match g.tensor_data_range(tensor, start_byte, len) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("ERROR: {}", e);
            return ExitCode::FAILURE;
        }
    };
    let mut out = vec![0f32; n];
    if let Err(e) = inferram::dequant::dequant_tensor(tensor.dtype, data, &mut out) {
        eprintln!("ERROR: dequant: {}", e);
        return ExitCode::FAILURE;
    }
    if let Err(e) = std::fs::write(&args[4], data) {
        eprintln!("ERROR: writing {}: {}", args[4], e);
        return ExitCode::FAILURE;
    }
    let mut f32_bytes = Vec::with_capacity(n * 4);
    for v in &out {
        f32_bytes.extend_from_slice(&v.to_le_bytes());
    }
    if let Err(e) = std::fs::write(&args[5], &f32_bytes) {
        eprintln!("ERROR: writing {}: {}", args[5], e);
        return ExitCode::FAILURE;
    }
    println!(
        "dtype={} elems={} raw={} f32={}",
        tensor.dtype, n, args[4], args[5]
    );
    ExitCode::SUCCESS
}

fn format_value(v: &gguf::Value) -> String {
    use gguf::Value::*;
    match v {
        I8(x) => x.to_string(),
        U8(x) => x.to_string(),
        I16(x) => x.to_string(),
        U16(x) => x.to_string(),
        I32(x) => x.to_string(),
        U32(x) => x.to_string(),
        F32(x) => x.to_string(),
        Bool(x) => x.to_string(),
        Str(x) => format!("{:?}", x),
        U64(x) => x.to_string(),
        I64(x) => x.to_string(),
        F64(x) => x.to_string(),
        Array(a) => {
            let mut s = format!("[{} items: ", a.len());
            for (i, e) in a.iter().take(4).enumerate() {
                if i > 0 {
                    s += ", ";
                }
                s.push_str(&format_value(e));
            }
            if a.len() > 4 {
                s += ", ...";
            }
            s.push(']');
            s
        }
    }
}

fn truncate(s: &str, max: usize) -> String {
    if s.len() <= max {
        s.to_string()
    } else {
        let mut end = max;
        while !s.is_char_boundary(end) {
            end -= 1;
        }
        format!("{}...", &s[..end])
    }
}
