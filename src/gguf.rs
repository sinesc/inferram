//! GGUF v3 reader: mmap, metadata KV, tensor directory.
//!
//! Format facts verified against the Qwen4-35B-A3B artifacts (see prototype-plan.md section 1):
//!   * header: magic "GGUF", version u32 (=3), tensor_count u64, n_kv u64
//!   * metadata KV: key (u64 len + UTF-8 bytes), value type u32, value
//!   * metadata value types: 0 i8, 1 u8, 2 i16, 3 u16, 4 u32, 5 i32, 6 f32, 7 bool,
//!     8 string, 9 array, 10 u64, 11 i64, 12 f64
//!   * arrays are `[elem_type u32][count u64]` and elements carry NO per-element type prefix
//!   * tensor record: name (u64 len + UTF-8), n_dims u32, dims u64 each, type u32, offset u64
//!   * tensor offsets are relative to the data section, which starts at the position after the
//!     tensor directory aligned up to `general.alignment` (default 32), clamped to the file size
//!     (a shard may end before the aligned start; its payload then simply does not exist)
//!   * the tensor type enum of these files differs from upstream llama.cpp; the tables below are
//!     transcribed from Strata's `engine/include/strata/artifact/gguf_reader.hpp`, which is
//!     validated against these artifacts.

use std::collections::HashMap;
use std::fmt;
use std::path::Path;

use memmap2::Mmap;

#[derive(Debug)]
pub struct GgufError(pub String);

impl fmt::Display for GgufError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl std::error::Error for GgufError {}

type Result<T> = std::result::Result<T, GgufError>;

/// A GGUF metadata value. Strings are owned; arrays hold plain `Value`s.
#[derive(Debug, Clone)]
pub enum Value {
    I8(i8),
    U8(u8),
    I16(i16),
    U16(u16),
    I32(i32),
    U32(u32),
    F32(f32),
    Bool(bool),
    Str(String),
    Array(Vec<Value>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl Value {
    pub fn as_i8(&self) -> Option<i8> {
        match self {
            Value::I8(v) => Some(*v),
            _ => None,
        }
    }
    pub fn as_u8(&self) -> Option<u8> {
        match self {
            Value::U8(v) => Some(*v),
            _ => None,
        }
    }
    pub fn as_i16(&self) -> Option<i16> {
        match self {
            Value::I16(v) => Some(*v),
            _ => None,
        }
    }
    pub fn as_u16(&self) -> Option<u16> {
        match self {
            Value::U16(v) => Some(*v),
            _ => None,
        }
    }
    pub fn as_i32(&self) -> Option<i32> {
        match self {
            Value::I32(v) => Some(*v),
            _ => None,
        }
    }
    pub fn as_u32(&self) -> Option<u32> {
        match self {
            Value::U32(v) => Some(*v),
            _ => None,
        }
    }
    pub fn as_f32(&self) -> Option<f32> {
        match self {
            Value::F32(v) => Some(*v),
            _ => None,
        }
    }
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Value::Bool(v) => Some(*v),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(v) => Some(v),
            _ => None,
        }
    }
    pub fn as_array(&self) -> Option<&[Value]> {
        match self {
            Value::Array(v) => Some(v),
            _ => None,
        }
    }
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Value::U64(v) => Some(*v),
            _ => None,
        }
    }
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Value::I64(v) => Some(*v),
            _ => None,
        }
    }
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Value::F64(v) => Some(*v),
            _ => None,
        }
    }
}

/// Typed metadata access over the KV section.
#[derive(Debug, Default)]
pub struct Metadata {
    entries: Vec<(String, Value)>,
    index: HashMap<String, usize>,
}

impl Metadata {
    pub fn get(&self, key: &str) -> Option<&Value> {
        self.index.get(key).map(|&i| &self.entries[i].1)
    }

    pub fn keys(&self) -> impl Iterator<Item = &str> {
        self.entries.iter().map(|(k, _)| k.as_str())
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn get_str(&self, key: &str) -> Option<&str> {
        self.get(key).and_then(Value::as_str)
    }

    // The accessors below are deliberately width-lenient: GGUF writers vary in the
    // integer width they emit (these files use I16 for split.*, I32 arrays for rope
    // sections and token types, U32/U64 for the rest), and consumers want values,
    // not widths. The parser keeps the exact variant for debugging (gguf-debug).

    /// Any integer type as i64.
    pub fn get_int(&self, key: &str) -> Option<i64> {
        match self.get(key)? {
            Value::I8(v) => Some(*v as i64),
            Value::U8(v) => Some(*v as i64),
            Value::I16(v) => Some(*v as i64),
            Value::U16(v) => Some(*v as i64),
            Value::I32(v) => Some(*v as i64),
            Value::U32(v) => Some(*v as i64),
            Value::I64(v) => Some(*v),
            _ => None,
        }
    }

    /// Any non-negative integer type as u64.
    pub fn get_u64(&self, key: &str) -> Option<u64> {
        match self.get(key)? {
            Value::U64(v) => Some(*v),
            _ => self.get_int(key).and_then(|v| u64::try_from(v).ok()),
        }
    }

    /// F32 or F64 as f64.
    pub fn get_f64(&self, key: &str) -> Option<f64> {
        match self.get(key)? {
            Value::F32(v) => Some(*v as f64),
            Value::F64(v) => Some(*v),
            _ => None,
        }
    }

    pub fn get_bool(&self, key: &str) -> Option<bool> {
        self.get(key).and_then(Value::as_bool)
    }

    /// Array of any integer type as i64. None if the key is absent, not an array,
    /// or holds a non-integer element.
    fn arr_i64(&self, key: &str) -> Option<Vec<i64>> {
        let arr = self.get(key)?.as_array()?;
        arr.iter()
            .map(|v| match v {
                Value::I8(x) => Some(*x as i64),
                Value::U8(x) => Some(*x as i64),
                Value::I16(x) => Some(*x as i64),
                Value::U16(x) => Some(*x as i64),
                Value::I32(x) => Some(*x as i64),
                Value::U32(x) => Some(*x as i64),
                Value::I64(x) => Some(*x),
                Value::U64(x) => i64::try_from(*x).ok(),
                _ => None,
            })
            .collect()
    }

    pub fn arr_int(&self, key: &str) -> Option<Vec<i64>> {
        self.arr_i64(key)
    }

    pub fn arr_u64(&self, key: &str) -> Option<Vec<u64>> {
        self.arr_i64(key)?
            .into_iter()
            .map(|v| u64::try_from(v).ok())
            .collect()
    }

    pub fn arr_f64(&self, key: &str) -> Option<Vec<f64>> {
        let arr = self.get(key)?.as_array()?;
        arr.iter()
            .map(|v| match v {
                Value::F32(x) => Some(*x as f64),
                Value::F64(x) => Some(*x),
                _ => None,
            })
            .collect()
    }

    pub fn arr_bool(&self, key: &str) -> Option<Vec<bool>> {
        self.get(key)?
            .as_array()?
            .iter()
            .map(Value::as_bool)
            .collect()
    }

    pub fn arr_str(&self, key: &str) -> Option<Vec<&str>> {
        self.get(key)?
            .as_array()?
            .iter()
            .map(Value::as_str)
            .collect()
    }
}

/// One tensor directory entry.
#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    /// Dimensions in GGUF order: `[ne0, ne1, ...]`, ne0 is the contiguous axis.
    pub dims: Vec<u64>,
    /// GGUF tensor type id (see `type_name`).
    pub dtype: u32,
    /// Byte offset of the tensor data relative to the data section start.
    pub offset: u64,
}

impl TensorInfo {
    /// Element count (product of dims; a 0-dim scalar tensor has 1 element).
    pub fn elements(&self) -> u64 {
        self.dims.iter().product()
    }

    /// Byte size of the tensor payload, if the dtype geometry is known.
    pub fn byte_size(&self) -> Option<u64> {
        let (elems, bytes) = block_geometry(self.dtype)?;
        let n = self.elements();
        if !n.is_multiple_of(elems as u64) {
            // Not a whole number of blocks; report the rounded-up size so bracket
            // checks stay conservative rather than silently passing.
            return Some((n / elems as u64 + 1) * bytes as u64);
        }
        Some(n / elems as u64 * bytes as u64)
    }
}

/// GGUF tensor type name (this artifact family's enum, not upstream llama.cpp's).
pub fn type_name(t: u32) -> &'static str {
    match t {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        6 => "Q5_0",
        7 => "Q5_1",
        8 => "Q8_0",
        9 => "Q8_1",
        10 => "Q2_K",
        11 => "Q3_K",
        12 => "Q4_K",
        13 => "Q5_K",
        14 => "Q6_K",
        15 => "Q8_K",
        16 => "IQ2_XXS",
        17 => "IQ2_XS",
        18 => "IQ3_XXS",
        19 => "IQ1_S",
        20 => "IQ4_NL",
        21 => "IQ3_S",
        22 => "IQ2_S",
        23 => "IQ4_XS",
        24 => "I8",
        29 => "IQ1_M",
        30 => "BF16",
        34 => "TQ1_0",
        35 => "TQ2_0",
        39 => "MXFP4",
        40 => "NVFP4",
        41 => "Q1_0",
        42 => "Q2_0",
        43 => "F8_E4M3",
        143 => "PTQ1_0",
        144 => "TQ2_T",
        145 => "TQK6",
        146 => "TQK7",
        147 => "TQP5",
        148 => "TQP6",
        149 => "TQP7",
        _ => "?",
    }
}

/// Block geometry: `(elements per block, bytes per block)`.
/// Transcribed from Strata's `block_geometry`, validated against these artifacts.
pub fn block_geometry(t: u32) -> Option<(u32, u32)> {
    let (elems, bytes) = match t {
        0 => (1, 4),
        1 | 30 => (1, 2),
        2 => (32, 18),
        3 => (32, 20),
        6 => (32, 22),
        7 => (32, 24),
        8 => (32, 34),
        9 => (32, 36),
        10 => (256, 84),
        11 => (256, 110),
        12 => (256, 144),
        13 => (256, 176),
        14 => (256, 210),
        16 => (256, 66),
        17 => (256, 74),
        18 => (256, 98),
        19 => (256, 50), // IQ1_S
        20 => (32, 18),
        21 => (256, 110),  // IQ3_S
        22 => (256, 82),   // IQ2_S
        23 => (256, 136),  // IQ4_XS
        29 => (256, 56),   // IQ1_M
        24 | 43 => (1, 1), // I8 / F8_E4M3: one byte per value
        40 => (64, 36),    // NVFP4
        39 => (32, 17),    // MXFP4
        42 => (64, 18),    // Q2_0
        // APR trellis types: 128 values = fp16 scale + K-bit steps
        143 => (128, 28),
        144 => (128, 34),
        145 => (128, 26),
        146 => (128, 30),
        147 => (128, 42),
        148 => (128, 50),
        149 => (128, 58),
        _ => return None,
    };
    Some((elems, bytes))
}

/// A memory-mapped GGUF file.
#[derive(Debug)]
pub struct GgufFile {
    path: std::path::PathBuf,
    mmap: Mmap,
    version: u32,
    alignment: u64,
    data_start: u64,
    meta: Metadata,
    tensors: Vec<TensorInfo>,
}

impl GgufFile {
    pub fn open(path: &Path) -> Result<Self> {
        let file = std::fs::File::open(path)
            .map_err(|e| GgufError(format!("open {}: {}", path.display(), e)))?;
        let len = file.metadata().map_err(|e| GgufError(e.to_string()))?.len() as usize;
        // SAFETY: read-only mapping of a file we own for the lifetime of the struct.
        let mmap = unsafe { Mmap::map(&file) }.map_err(|e| GgufError(format!("mmap: {}", e)))?;

        let mut r = Reader::new(&mmap);
        let magic = r.bytes(4)?;
        if magic != b"GGUF" {
            return Err(GgufError(format!(
                "{}: bad magic {:?}",
                path.display(),
                magic
            )));
        }
        let version = r.u32()?;
        if version != 3 {
            return Err(GgufError(format!(
                "{}: unsupported GGUF version {}",
                path.display(),
                version
            )));
        }
        let n_tensors = r.u64()?;
        let n_kv = r.u64()?;

        let mut meta = Metadata::default();
        for _ in 0..n_kv {
            let key = r.string()?;
            let value = r.value()?;
            if meta.index.contains_key(&key) {
                return Err(GgufError(format!(
                    "{}: duplicate metadata key {}",
                    path.display(),
                    key
                )));
            }
            meta.index.insert(key.clone(), meta.entries.len());
            meta.entries.push((key, value));
        }

        let mut tensors = Vec::with_capacity(n_tensors as usize);
        for _ in 0..n_tensors {
            let name = r.string()?;
            let n_dims = r.u32()?;
            if n_dims > 8 {
                return Err(GgufError(format!(
                    "{}: tensor {} has {} dims (> 8)",
                    path.display(),
                    name,
                    n_dims
                )));
            }
            let mut dims = Vec::with_capacity(n_dims as usize);
            for _ in 0..n_dims {
                dims.push(r.u64()?);
            }
            let dtype = r.u32()?;
            let offset = r.u64()?;
            tensors.push(TensorInfo {
                name,
                dims,
                dtype,
                offset,
            });
        }

        let alignment = meta
            .get_u64("general.alignment")
            .filter(|a| *a > 0)
            .unwrap_or(32);
        // The data section starts after the tensor directory, aligned up. A shard may end
        // before the aligned start (its payload then simply does not exist); clamp.
        let data_start = {
            let pos = r.pos() as u64;
            let aligned = pos.div_ceil(alignment) * alignment;
            aligned.min(len as u64)
        };

        // Extent check: when a payload exists, every tensor of a known dtype must fit
        // inside it. Catches truncated files and wrong geometry at open time.
        // (A shard with no payload - data_start clamped to the file size - is left alone,
        // matching Strata's leniency for header-only shards.)
        let payload = (len as u64).saturating_sub(data_start);
        if payload > 0 {
            for t in &tensors {
                let Some((elems, bytes)) = block_geometry(t.dtype) else {
                    continue; // unknown dtype: tensor_data/validate_layout report it later
                };
                let n = t.dims.iter().product::<u64>();
                let size = n / elems as u64 * bytes as u64;
                if t.offset.checked_add(size).is_none_or(|end| end > payload) {
                    return Err(GgufError(format!(
                        "{}: tensor {} ({} bytes at offset {}) exceeds the {} byte payload",
                        path.display(),
                        t.name,
                        size,
                        t.offset,
                        payload
                    )));
                }
            }
        }

        Ok(Self {
            path: path.to_path_buf(),
            mmap,
            version,
            alignment,
            data_start,
            meta,
            tensors,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
    pub fn version(&self) -> u32 {
        self.version
    }
    pub fn alignment(&self) -> u64 {
        self.alignment
    }
    pub fn data_start(&self) -> u64 {
        self.data_start
    }
    pub fn file_size(&self) -> u64 {
        self.mmap.len() as u64
    }
    pub fn meta(&self) -> &Metadata {
        &self.meta
    }
    pub fn tensors(&self) -> &[TensorInfo] {
        &self.tensors
    }
    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.iter().find(|t| t.name == name)
    }

    /// Bytes of a tensor's payload (bounds-checked against the mapping).
    pub fn tensor_data(&self, t: &TensorInfo) -> Result<&[u8]> {
        let size = t
            .byte_size()
            .ok_or_else(|| GgufError(format!("tensor {}: unknown dtype {}", t.name, t.dtype)))?;
        let start = self
            .data_start
            .checked_add(t.offset)
            .ok_or_else(|| GgufError(format!("tensor {}: offset overflow", t.name)))?;
        let end = start
            .checked_add(size)
            .ok_or_else(|| GgufError(format!("tensor {}: size overflow", t.name)))?;
        if end > self.mmap.len() as u64 {
            return Err(GgufError(format!(
                "tensor {}: payload {}..{} exceeds file size {}",
                t.name,
                start,
                end,
                self.mmap.len()
            )));
        }
        Ok(&self.mmap[start as usize..end as usize])
    }

    /// Bytes [start_byte .. start_byte + len) of a tensor's payload (bounds-checked).
    /// Absolute file offset of a byte range inside a tensor, for readers that use
    /// `pread` on their own descriptor instead of this mapping (the GPU upload
    /// threads). Bounds checking is inherited from [`Self::tensor_data_range`].
    pub fn tensor_file_range(
        &self,
        t: &TensorInfo,
        start_byte: u64,
        len: u64,
    ) -> Result<(u64, usize)> {
        let s = self.tensor_data_range(t, start_byte, len)?;
        let off = s.as_ptr() as usize - self.mmap.as_ptr() as usize;
        Ok((off as u64, len as usize))
    }

    /// Bytes at an absolute file offset (bounds-checked against the mapping).
    /// Used by the host CPU share path to read expert slices from the mmap
    /// without re-scanning the tensor directory.
    pub fn file_range(&self, off: u64, len: usize) -> Result<&[u8]> {
        let start = usize::try_from(off).map_err(|_| GgufError("offset overflow".into()))?;
        let end = start
            .checked_add(len)
            .ok_or_else(|| GgufError("range overflow".into()))?;
        if end > self.mmap.len() {
            return Err(GgufError(format!(
                "file range {}..{} exceeds file size {}",
                start,
                end,
                self.mmap.len()
            )));
        }
        Ok(&self.mmap[start..end])
    }

    pub fn tensor_data_range(&self, t: &TensorInfo, start_byte: u64, len: u64) -> Result<&[u8]> {
        let base = self
            .data_start
            .checked_add(t.offset)
            .ok_or_else(|| GgufError(format!("tensor {}: offset overflow", t.name)))?;
        let start = base
            .checked_add(start_byte)
            .ok_or_else(|| GgufError(format!("tensor {}: start overflow", t.name)))?;
        let end = start
            .checked_add(len)
            .ok_or_else(|| GgufError(format!("tensor {}: range overflow", t.name)))?;
        if end > self.mmap.len() as u64 {
            return Err(GgufError(format!(
                "tensor {}: range {}..{} exceeds file size {}",
                t.name,
                start,
                end,
                self.mmap.len()
            )));
        }
        Ok(&self.mmap[start as usize..end as usize])
    }

    /// Validate the tensor directory against the file layout: every tensor's byte size
    /// must fit in the gap between its offset and the next tensor's offset (GGUF aligns
    /// every tensor, so the gap is >= the size), and the last tensor must fit in the file.
    /// This is the same bracket test Strata's reader runs; it catches wrong geometry
    /// tables and wrong data_start without needing to dequantize anything.
    pub fn validate_layout(&self) -> Result<()> {
        let mut ordered: Vec<&TensorInfo> = self.tensors.iter().collect();
        ordered.sort_by_key(|t| t.offset);
        let payload = self.file_size().saturating_sub(self.data_start);
        for (i, t) in ordered.iter().enumerate() {
            let size = t.byte_size().ok_or_else(|| {
                GgufError(format!("tensor {}: unknown dtype {}", t.name, t.dtype))
            })?;
            let end = t
                .offset
                .checked_add(size)
                .ok_or_else(|| GgufError(format!("tensor {}: offset overflow", t.name)))?;
            if end > payload {
                return Err(GgufError(format!(
                    "tensor {}: ends at {} but payload is only {} bytes",
                    t.name, end, payload
                )));
            }
            if let Some(next) = ordered.get(i + 1) {
                if size > next.offset - t.offset {
                    return Err(GgufError(format!(
                        "tensor {}: size {} overflows gap {} to next tensor {}",
                        t.name,
                        size,
                        next.offset - t.offset,
                        next.name
                    )));
                }
            }
        }
        Ok(())
    }
}

/// The two-shard Qwen4-35B-A3B model: trunk shard + engram (PLE table) shard.
#[derive(Debug)]
pub struct ModelPair {
    pub trunk: GgufFile,
    pub engram: GgufFile,
}

/// Open and cross-validate the two shards of the model.
pub fn open_model_pair(weights: &Path, engram: &Path) -> Result<ModelPair> {
    let trunk = GgufFile::open(weights)?;
    let eng = GgufFile::open(engram)?;

    let arch = trunk
        .meta()
        .get_str("general.architecture")
        .ok_or_else(|| GgufError("trunk: missing general.architecture".into()))?;
    if arch != "qwen4exp" {
        return Err(GgufError(format!(
            "trunk: unexpected architecture {}",
            arch
        )));
    }

    for (which, f) in [("trunk", &trunk), ("engram", &eng)] {
        let count = f
            .meta()
            .get_u64("split.count")
            .ok_or_else(|| GgufError(format!("{}: missing split.count", which)))?;
        if count != 2 {
            return Err(GgufError(format!(
                "{}: split.count is {}, expected 2",
                which, count
            )));
        }
    }
    let trunk_no = trunk.meta().get_u64("split.no").unwrap_or(u64::MAX);
    let eng_no = eng.meta().get_u64("split.no").unwrap_or(u64::MAX);
    if trunk_no != 0 || eng_no != 1 {
        return Err(GgufError(format!(
            "split.no: trunk {} engram {}, expected 0 and 1",
            trunk_no, eng_no
        )));
    }
    let declared_total = trunk
        .meta()
        .get_u64("split.tensors.count")
        .or_else(|| eng.meta().get_u64("split.tensors.count"))
        .ok_or_else(|| GgufError("missing split.tensors.count".into()))?;
    let actual_total = trunk.tensors().len() as u64 + eng.tensors().len() as u64;
    if declared_total != actual_total {
        return Err(GgufError(format!(
            "split.tensors.count declares {} but the shards hold {}",
            declared_total, actual_total
        )));
    }
    // The engram shard must hold exactly the PLE table.
    if eng.tensors().len() != 1 || eng.tensors()[0].name != "per_layer_token_embd.weight" {
        return Err(GgufError(format!(
            "engram: expected exactly one tensor per_layer_token_embd.weight, got {:?}",
            eng.tensors()
                .iter()
                .map(|t| t.name.as_str())
                .collect::<Vec<_>>()
        )));
    }

    trunk.validate_layout()?;
    eng.validate_layout()?;

    Ok(ModelPair { trunk, engram: eng })
}

// ---- parsing cursor -----------------------------------------------------------

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn pos(&self) -> usize {
        self.pos
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        if self.pos + n > self.buf.len() {
            return Err(GgufError(format!(
                "unexpected end of file at offset {} (wanted {} bytes)",
                self.pos, n
            )));
        }
        let s = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }

    fn bytes(&mut self, n: usize) -> Result<&'a [u8]> {
        self.take(n)
    }

    fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn i8(&mut self) -> Result<i8> {
        Ok(self.take(1)?[0] as i8)
    }
    fn i32(&mut self) -> Result<i32> {
        Ok(i32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn i64(&mut self) -> Result<i64> {
        Ok(i64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn f32(&mut self) -> Result<f32> {
        Ok(f32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn f64(&mut self) -> Result<f64> {
        Ok(f64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn bool(&mut self) -> Result<bool> {
        Ok(self.take(1)?[0] != 0)
    }

    fn string(&mut self) -> Result<String> {
        let n = self.u64()?;
        if n > self.buf.len() as u64 {
            return Err(GgufError(format!(
                "string length {} exceeds file size at offset {}",
                n, self.pos
            )));
        }
        let s = self.take(n as usize)?;
        String::from_utf8(s.to_vec()).map_err(|e| {
            GgufError(format!(
                "invalid UTF-8 string at offset {}: {}",
                self.pos, e
            ))
        })
    }

    /// A metadata value: type-prefixed.
    fn value(&mut self) -> Result<Value> {
        let t = self.u32()?;
        self.scalar(t)
    }

    /// A value of a known type without a prefix (array elements).
    fn scalar(&mut self, t: u32) -> Result<Value> {
        Ok(match t {
            0 => Value::I8(self.i8()?),
            1 => Value::U8(self.take(1)?[0]),
            2 => Value::I16(self.u16()? as i16),
            3 => Value::U16(self.u16()?),
            4 => Value::U32(self.u32()?),
            5 => Value::I32(self.i32()?),
            6 => Value::F32(self.f32()?),
            7 => Value::Bool(self.bool()?),
            8 => Value::Str(self.string()?),
            9 => {
                // array: [elem_type u32][count u64], elements without type prefix
                let elem = self.u32()?;
                let count = self.u64()?;
                if count > self.buf.len() as u64 {
                    return Err(GgufError(format!(
                        "array count {} exceeds file size at offset {}",
                        count, self.pos
                    )));
                }
                let mut v = Vec::with_capacity(count.min(1024) as usize);
                for _ in 0..count {
                    v.push(self.scalar(elem)?);
                }
                Value::Array(v)
            }
            10 => Value::U64(self.u64()?),
            11 => Value::I64(self.i64()?),
            12 => Value::F64(self.f64()?),
            other => {
                return Err(GgufError(format!(
                    "unknown metadata value type {} at offset {}",
                    other, self.pos
                )))
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn put_str(out: &mut Vec<u8>, s: &str) {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }

    /// Build a tiny synthetic GGUF exercising every metadata value type we use.
    /// Returns (bytes, expected data_start).
    fn synth() -> (Vec<u8>, usize) {
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&2u64.to_le_bytes()); // tensors
        out.extend_from_slice(&6u64.to_le_bytes()); // kv
                                                    // kv 1: string
        put_str(&mut out, "general.architecture");
        out.extend_from_slice(&8u32.to_le_bytes());
        put_str(&mut out, "qwen4exp");
        // kv 2: u32
        put_str(&mut out, "qwen4exp.block_count");
        out.extend_from_slice(&4u32.to_le_bytes());
        out.extend_from_slice(&41u32.to_le_bytes());
        // kv 3: bool
        put_str(&mut out, "general.add_bos");
        out.extend_from_slice(&7u32.to_le_bytes());
        out.push(0);
        // kv 4: f64
        put_str(&mut out, "qwen4exp.rope.freq_base");
        out.extend_from_slice(&12u32.to_le_bytes());
        out.extend_from_slice(&1e7f64.to_le_bytes());
        // kv 5: array of u32
        put_str(&mut out, "qwen4exp.rope.dimension_sections");
        out.extend_from_slice(&9u32.to_le_bytes());
        out.extend_from_slice(&4u32.to_le_bytes()); // elem type u32
        out.extend_from_slice(&4u64.to_le_bytes()); // count
        for v in [11u32, 11, 10, 0] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        // kv 6: array of strings
        put_str(&mut out, "general.tags");
        out.extend_from_slice(&9u32.to_le_bytes());
        out.extend_from_slice(&8u32.to_le_bytes()); // elem type string
        out.extend_from_slice(&2u64.to_le_bytes());
        put_str(&mut out, "unsloth");
        put_str(&mut out, "test");
        // tensor directory
        put_str(&mut out, "t.f32");
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&4u64.to_le_bytes());
        out.extend_from_slice(&2u64.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes()); // F32
        out.extend_from_slice(&0u64.to_le_bytes()); // offset
        put_str(&mut out, "t.q8");
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&64u64.to_le_bytes());
        out.extend_from_slice(&8u32.to_le_bytes()); // Q8_0
        out.extend_from_slice(&32u64.to_le_bytes()); // offset: 8 f32 = 32 bytes
                                                     // pad to 32-byte alignment, then payload
        while out.len() % 32 != 0 {
            out.push(0);
        }
        let data_start = out.len();
        for _ in 0..8 {
            out.extend_from_slice(&0.5f32.to_le_bytes());
        }
        // Q8_0: two blocks of 34 bytes = 68 bytes; fill with a pattern
        for b in 0..2u8 {
            out.push(0x40 | b); // fake scale byte
            out.extend_from_slice(&[b; 32]);
            out.extend_from_slice(&[0, 0]); // fake min bytes
        }
        (out, data_start)
    }

    #[test]
    fn parses_synthetic_file() {
        let dir = std::env::temp_dir().join("inferram-test-synth");
        std::fs::create_dir_all(&dir).unwrap();
        let (bytes, expected_data_start) = synth();
        let path = dir.join("synth.gguf");
        std::fs::write(&path, &bytes).unwrap();
        let g = GgufFile::open(&path).unwrap();

        assert_eq!(g.version(), 3);
        assert_eq!(g.alignment(), 32);
        assert_eq!(g.data_start() as usize, expected_data_start);
        assert_eq!(g.tensors().len(), 2);

        let m = g.meta();
        assert_eq!(m.get_str("general.architecture"), Some("qwen4exp"));
        assert_eq!(m.get_u64("qwen4exp.block_count"), Some(41));
        assert_eq!(m.get_bool("general.add_bos"), Some(false));
        assert_eq!(m.get_f64("qwen4exp.rope.freq_base"), Some(1e7));
        assert_eq!(
            m.arr_int("qwen4exp.rope.dimension_sections"),
            Some(vec![11, 11, 10, 0])
        );
        assert_eq!(m.arr_str("general.tags"), Some(vec!["unsloth", "test"]));
        // wrong-type accessors return None
        assert_eq!(m.arr_u64("general.tags"), None);
        assert_eq!(m.get_u64("general.architecture"), None);

        let tf32 = g.tensor("t.f32").unwrap();
        assert_eq!(tf32.dims, vec![4, 2]);
        assert_eq!(tf32.elements(), 8);
        assert_eq!(tf32.byte_size(), Some(32));
        let data = g.tensor_data(tf32).unwrap();
        assert_eq!(data.len(), 32);
        assert_eq!(f32::from_le_bytes(data[0..4].try_into().unwrap()), 0.5);

        let tq8 = g.tensor("t.q8").unwrap();
        assert_eq!(tq8.dims, vec![64]);
        assert_eq!(tq8.byte_size(), Some(68)); // 2 blocks of 34
        assert_eq!(g.tensor_data(tq8).unwrap().len(), 68);

        g.validate_layout().unwrap();
    }

    #[test]
    fn rejects_bad_magic() {
        let dir = std::env::temp_dir().join("inferram-test-synth");
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("bad.gguf");
        std::fs::write(&p, b"XXXX").unwrap();
        assert!(GgufFile::open(&p).is_err());
    }

    #[test]
    fn rejects_truncated_file() {
        let dir = std::env::temp_dir().join("inferram-test-synth");
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("trunc.gguf");
        let (full, _) = synth();
        std::fs::write(&p, &full[..full.len() - 10]).unwrap();
        assert!(GgufFile::open(&p).is_err());
    }

    #[test]
    fn unknown_dtype_has_no_geometry() {
        assert!(block_geometry(99).is_none());
        assert_eq!(type_name(99), "?");
        assert!(block_geometry(23).is_some()); // IQ4_XS
    }
}
