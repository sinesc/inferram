//! KV cache geometry and host-backed storage helpers.
//!
//! Device-only sessions (`cap <= kv_resident`) keep the original f16 K/V
//! buffers in VRAM. Host-backed sessions store the full-context KV rows in
//! pinned, device-mapped host memory and keep a sliding VRAM ring of the most
//! recent `kv_resident` cells per full-attention layer.

use std::sync::atomic::{AtomicU64, Ordering};

use crate::arch::Arch;
use crate::backend::R;
use crate::backend::cpu::model::ModelError;

/// Per-cell quantized KV group: one f16 scale per 64 values (K and V each).
pub const KV_GROUP: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvCache {
    Auto,
    Fp16,
    Int8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvFormat {
    Fp16,
    Int8,
}

impl KvCache {
    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "auto" => Some(KvCache::Auto),
            "fp16" => Some(KvCache::Fp16),
            "int8" => Some(KvCache::Int8),
            _ => None,
        }
    }

    /// `auto`: fp16 for device-only sessions, int8 for host-backed sessions.
    pub fn resolve(self, host_backed: bool) -> KvFormat {
        match self {
            KvCache::Auto if host_backed => KvFormat::Int8,
            KvCache::Auto | KvCache::Fp16 => KvFormat::Fp16,
            KvCache::Int8 => KvFormat::Int8,
        }
    }
}

impl KvFormat {
    pub fn as_u32(self) -> u32 {
        match self {
            KvFormat::Fp16 => 0,
            KvFormat::Int8 => 1,
        }
    }
    pub fn row_bytes(self, n_kv: usize, head_dim: usize) -> usize {
        let elems = n_kv * head_dim;
        match self {
            KvFormat::Fp16 => elems * 2 * 2,
            KvFormat::Int8 => elems * 2 + 2 * (elems / KV_GROUP) * 2,
        }
    }
}

pub const DEFAULT_KV_RESIDENT: usize = 32768;

/// Old-cell staging granularity: contiguous 64-cell blocks copied from the
/// pinned host backing into per-layer VRAM staging slots on the KV stream.
pub const KV_STAGE_BLOCK: usize = 64;
/// Maximum staging slots per full-attention layer (clamped by cap/64).
pub const KV_STAGE_SLOTS: usize = 128;
/// Table entry for a block that is not currently staged.
pub const KV_STAGE_EMPTY: u32 = u32::MAX;

/// Number of staged blocks a host-backed session of `cap` positions can hold
/// per full-attention layer (never more than the number of blocks).
pub fn stage_slots(cap: usize) -> usize {
    KV_STAGE_SLOTS.min(cap.div_ceil(KV_STAGE_BLOCK).max(1))
}

/// Number of block-directory entries per layer (one per 64-cell block).
pub fn stage_table_entries(cap: usize) -> usize {
    cap.div_ceil(KV_STAGE_BLOCK).max(1)
}

/// Whether a session can ever enter the QSA select regime where old-cell
/// staging is used (a short-cap session stays dense and needs no staging VRAM).
pub fn staging_eligible(arch: &Arch, cap: usize) -> bool {
    let ratio_max = arch.compress_ratios.iter().copied().max().unwrap_or(0);
    if ratio_max == 0 || arch.indexer_top_k == 0 {
        return false;
    }
    let width = arch.indexer_top_k + ratio_max - 1;
    cap > width
}

/// VRAM bytes for per-layer decode staging (staged block rows + block tables).
pub fn kv_stage_vram_bytes(
    arch: &Arch,
    cap: usize,
    host_backed: bool,
    format: KvFormat,
) -> usize {
    if !host_backed || !staging_eligible(arch, cap) {
        return 0;
    }
    let row = format.row_bytes(arch.n_head_kv, arch.head_dim);
    let slots = stage_slots(cap);
    let table = stage_table_entries(cap) * std::mem::size_of::<u32>();
    let n_full = (0..arch.n_layer)
        .filter(|&il| !arch.recurrent[il])
        .count();
    n_full * (slots * KV_STAGE_BLOCK * row + table)
}

/// Cumulative decode-selection staging counters (process lifetime).
pub static KV_MISS_CELLS: AtomicU64 = AtomicU64::new(0);
pub static KV_STAGED_BLOCKS: AtomicU64 = AtomicU64::new(0);
pub static KV_STAGED_BYTES: AtomicU64 = AtomicU64::new(0);
pub static KV_FALLBACK_CELLS: AtomicU64 = AtomicU64::new(0);

/// (selected cells outside the VRAM ring, blocks copied, bytes copied,
/// selected cells left on the direct host fallback)
pub fn staging_stats() -> (u64, u64, u64, u64) {
    (
        KV_MISS_CELLS.load(Ordering::Relaxed),
        KV_STAGED_BLOCKS.load(Ordering::Relaxed),
        KV_STAGED_BYTES.load(Ordering::Relaxed),
        KV_FALLBACK_CELLS.load(Ordering::Relaxed),
    )
}

pub fn note_staging(miss_cells: u64, blocks: u64, bytes: u64, fallback_cells: u64) {
    if miss_cells > 0 {
        KV_MISS_CELLS.fetch_add(miss_cells, Ordering::Relaxed);
    }
    if blocks > 0 {
        KV_STAGED_BLOCKS.fetch_add(blocks, Ordering::Relaxed);
        KV_STAGED_BYTES.fetch_add(bytes, Ordering::Relaxed);
    }
    if fallback_cells > 0 {
        KV_FALLBACK_CELLS.fetch_add(fallback_cells, Ordering::Relaxed);
    }
}

pub fn validate_kv_resident(n: usize) -> R<()> {
    if n == 0 || !n.is_power_of_two() {
        return Err(ModelError(format!(
            "--kv-resident must be a power of two > 0 (got {n})"
        )));
    }
    Ok(())
}

pub fn is_host_backed(cap: usize, kv_resident: usize) -> bool {
    cap > kv_resident
}

/// Decode old-KV staging can be disabled with `INFERRAM_KV_STAGE=0` for A/B
/// testing (it then reads mapped host memory directly).
pub fn stage_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("INFERRAM_KV_STAGE") {
        Ok(v) => !(v == "0" || v.eq_ignore_ascii_case("off") || v.eq_ignore_ascii_case("false")),
        Err(_) => true,
    })
}

/// VRAM bytes for host-backed KV with an explicit ring size, or full device
/// storage when `!host_backed`.
pub fn kv_storage_vram_bytes(
    arch: &Arch,
    cap: usize,
    host_backed: bool,
    format: KvFormat,
    kv_resident: usize,
) -> usize {
    let mut bytes = 0usize;
    for il in 0..arch.n_layer {
        if arch.recurrent[il] {
            continue;
        }
        let row = format.row_bytes(arch.n_head_kv, arch.head_dim);
        if host_backed {
            bytes += kv_resident.min(cap) * row;
        } else {
            bytes += cap * row;
        }
    }
    bytes
}

/// Pinned host backing bytes for the full-context KV (0 for device-only).
pub fn kv_host_bytes(arch: &Arch, cap: usize, host_backed: bool, format: KvFormat) -> usize {
    if !host_backed {
        return 0;
    }
    let row = format.row_bytes(arch.n_head_kv, arch.head_dim);
    let n_full = (0..arch.n_layer)
        .filter(|&il| !arch.recurrent[il])
        .count();
    n_full * cap * row
}

/// Valid ring range after appending `bt` positions starting at `pos0`.
/// Empty is encoded as `(u32::MAX, 0)`.
pub fn ring_range_after(
    old_start: u32,
    old_end: u32,
    pos0: u32,
    bt: u32,
    resident: u32,
) -> (u32, u32) {
    if bt == 0 {
        return (old_start, old_end);
    }
    let first = pos0;
    let last = pos0 + bt - 1;
    let start = if old_start > old_end {
        first
    } else {
        old_start
    };
    let span = last.saturating_sub(start) + 1;
    let start = if span > resident {
        last + 1 - resident
    } else {
        start
    };
    (start, last)
}

/// Trivial host-memory preflight: Linux `/proc/meminfo` `MemAvailable` when
/// readable, otherwise skip and let the pinned allocation report its error.
pub fn check_host_ram(need_bytes: usize) -> R<()> {
    let Ok(text) = std::fs::read_to_string("/proc/meminfo") else {
        return Ok(());
    };
    let available_kib = text
        .lines()
        .find_map(|l| l.strip_prefix("MemAvailable:"))
        .and_then(|r| r.split_whitespace().next())
        .and_then(|n| n.parse::<u64>().ok());
    let Some(kib) = available_kib else {
        return Ok(());
    };
    let need = need_bytes.saturating_add(256 << 20) as u64 / 1024;
    if need > kib {
        return Err(ModelError(format!(
            "host KV needs {:.0} MiB plus 256 MiB headroom, but only {:.0} MiB RAM is available; lower --ctx",
            need_bytes as f64 / ((1usize << 20) as f64),
            kib as f64 / 1024.0
        )));
    }
    Ok(())
}
