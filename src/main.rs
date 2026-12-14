//! Inferram - Qwen4-35B-A3B (qwen4exp) inference engine, CPU prototype.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use inferram::gguf::{self, GgufFile};

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(|s| s.as_str()) {
        Some("gguf-info") => cmd_gguf_info(&args[1..]),
        Some("gguf-debug") => cmd_gguf_debug(&args[1..]),
        Some("dq-blocks") => cmd_dq_blocks(&args[1..]),
        _ => {
            eprintln!("inferram - Qwen4-35B-A3B inference engine (prototype)");
            eprintln!();
            eprintln!("usage:");
            eprintln!("  inferram gguf-info [--tensors] <file.gguf> [more.gguf ...]");
            eprintln!("  inferram gguf-debug <file.gguf> <key> [key ...]");
            eprintln!("  inferram dq-blocks <file.gguf> <tensor> <first_elem> <n_elems> <raw.bin> <f32.bin>");
            eprintln!();
            eprintln!("commands:");
            eprintln!("  gguf-info   parse GGUF file(s), validate layout, print a summary");
            eprintln!("              (two files = cross-validate the trunk/engram shard pair;");
            eprintln!("               --tensors lists every tensor with its dtype)");
            eprintln!("  gguf-debug  print the raw parsed Value of metadata keys");
            eprintln!("  dq-blocks   dump raw bytes + dequantized f32 of an element range");
            eprintln!("              (debug/verification aid, see scripts/)");
            ExitCode::FAILURE
        }
    }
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
