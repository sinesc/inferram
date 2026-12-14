//! Byte-level BPE tokenizer for Qwen4 (`tokenizer.ggml.pre = "qwen4"`).
//!
//! Ported from Strata's reference implementation of record
//! (`terminal/tools/strata_tokenizer.py`) and its engine codec
//! (`engine/src/spec/pack_bpe_codec.cpp`); the two agree, and both are checked
//! against the official tiktoken reference. The pieces:
//!
//! - GPT-2 byte-level alphabet: bytes 0x21..0x7E, 0xA1..0xAC, 0xAE..0xFF map
//!   to themselves; the other 68 bytes map to code points 256+n in byte order.
//! - Pre-tokenizer: the `qwen35` split rule (llama.cpp
//!   `LLAMA_VOCAB_PRE_TYPE_QWEN35`), implemented as a hand-written scanner
//!   (`match_pre_at`, ported from Strata's C++ codec - the regex crate cannot
//!   express the pattern's lookahead).
//! - BPE: repeatedly merge the adjacent pair with the LOWEST rank (leftmost on
//!   ties); linear scan for pieces up to 64 symbols, a (rank, position)-keyed
//!   min-heap beyond that. Both orders are identical.
//! - `ignore_merges` (on for `pre = "qwen4"`): if the whole piece, byte-mapped,
//!   is itself a vocab entry, emit it as one token; otherwise BPE as usual.
//! - Special tokens: type 3 (CONTROL) literals match only when `allow_special`
//!   is set; type 4 (USER_DEFINED) always match. Longest literal first.
//! - Decode: non-special tokens map their characters back through the inverse
//!   byte alphabet; special tokens emit their literal UTF-8.

use std::collections::HashMap;

use crate::gguf::GgufFile;
use crate::unicode_tables::{UNI_L, UNI_M, UNI_N, UNI_S};

#[derive(Debug)]
pub struct TokenizerError(pub String);

impl std::fmt::Display for TokenizerError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Literals matched instead of being BPE-split. Bucketed by first byte,
/// longest-first within a bucket (longest match wins, like a regex alternation
/// sorted by descending length).
#[derive(Default, Clone)]
struct SpecialMatcher {
    buckets: HashMap<u8, Vec<(String, u32)>>,
}

impl SpecialMatcher {
    fn insert(&mut self, s: &str, id: u32) {
        let first = s.as_bytes()[0];
        let b = self.buckets.entry(first).or_default();
        // keep longest-first; equal lengths keep insertion order (unique ids)
        let pos = b
            .iter()
            .position(|(t, _)| t.len() < s.len())
            .unwrap_or(b.len());
        b.insert(pos, (s.to_string(), id));
    }

    fn is_empty(&self) -> bool {
        self.buckets.is_empty()
    }

    /// Longest literal match at `pos` (a char boundary), if any.
    fn match_at(&self, text: &str, pos: usize) -> Option<(usize, u32)> {
        let b = text.as_bytes();
        if pos >= b.len() {
            return None;
        }
        let cands = self.buckets.get(&b[pos])?;
        let rest = &text[pos..];
        for (lit, id) in cands {
            if rest.starts_with(lit.as_str()) {
                return Some((pos + lit.len(), *id));
            }
        }
        None
    }
}

#[derive(Clone)]
pub struct Tokenizer {
    /// id -> token string in byte-mapped (BPE alphabet) form
    tokens: Vec<String>,
    /// token string -> id
    ids: HashMap<String, u32>,
    /// (left_id, right_id) -> (rank, merged_id); rank = index in the merges list
    merge_map: HashMap<(u32, u32), (u32, u32)>,
    token_types: Vec<u8>,
    /// type-4 literals: matched regardless of allow_special
    always: SpecialMatcher,
    /// type-3+4 literals: matched when allow_special
    special: SpecialMatcher,
    /// byte -> id of the single-character vocab token for that byte
    byte_to_id: [u32; 256],
    /// byte -> mapped code point (GPT-2 byte-level alphabet)
    byte_to_cp: [u32; 256],
    /// mapped code point (< 512) -> byte; -1 where unmapped
    cp_to_byte: [i16; 512],
    /// pre = "qwen4": whole-piece vocab shortcut before BPE
    ignore_merges: bool,
}

/// The GPT-2 byte-level alphabet: which code point a byte maps to.
/// Bytes 0x21..0x7E, 0xA1..0xAC, 0xAE..0xFF map to themselves; the other 68
/// bytes map to 256+n in byte order (space -> U+0120, newline -> U+010A, ...).
pub fn byte_cp(b: u8) -> u32 {
    let b = b as u32;
    if (0x21..=0x7e).contains(&b) || (0xa1..=0xac).contains(&b) || (0xae..=0xff).contains(&b) {
        return b;
    }
    // count non-kept bytes below b, add 256
    let mut n = 0u32;
    for x in 0..b {
        if !((0x21..=0x7e).contains(&x) || (0xa1..=0xac).contains(&x) || (0xae..=0xff).contains(&x))
        {
            n += 1;
        }
    }
    256 + n
}

fn in_ranges(ranges: &[(u32, u32)], cp: u32) -> bool {
    let mut lo = 0usize;
    let mut hi = ranges.len();
    while lo < hi {
        let mid = (lo + hi) / 2;
        if cp < ranges[mid].0 {
            hi = mid;
        } else if cp > ranges[mid].1 {
            lo = mid + 1;
        } else {
            return true;
        }
    }
    false
}

/// Unicode letter (\p{L}) - names mirror the C++ reference
#[allow(non_snake_case)]
#[inline]
fn is_L(c: char) -> bool {
    let u = c as u32;
    if u < 0x80 {
        matches!(u, 0x41..=0x5a | 0x61..=0x7a)
    } else {
        in_ranges(&UNI_L, u)
    }
}

/// Unicode combining mark (\p{M})
#[allow(non_snake_case)]
#[inline]
fn is_M(c: char) -> bool {
    let u = c as u32;
    u >= 0x80 && in_ranges(&UNI_M, u)
}

/// Unicode number (\p{N})
#[allow(non_snake_case)]
#[inline]
fn is_N(c: char) -> bool {
    let u = c as u32;
    if u < 0x80 {
        matches!(u, 0x30..=0x39)
    } else {
        in_ranges(&UNI_N, u)
    }
}

/// Unicode whitespace (\s): the regex module's definition for strings.
#[allow(non_snake_case)]
#[inline]
fn is_S(c: char) -> bool {
    let u = c as u32;
    if u < 0x80 {
        u == b' ' as u32 || (0x09..=0x0d).contains(&u) || (0x1c..=0x1f).contains(&u)
    } else {
        in_ranges(&UNI_S, u)
    }
}

#[inline]
fn is_crlf(c: char) -> bool {
    c == '\r' || c == '\n'
}

/// The qwen35/qwen4 pre-tokenizer split rule: the end (in code-point units) of
/// the piece starting at `c[i]`. Ported from Strata's `match_pre_at`
/// (pack_bpe_codec.cpp), which transcribes llama.cpp's
/// LLAMA_VOCAB_PRE_TYPE_QWEN35 pattern.
fn match_pre_at(c: &[char], i: usize) -> usize {
    let n = c.len();
    let is_lm = |cp: char| is_L(cp) || is_M(cp);
    let is_other = |cp: char| !is_S(cp) && !is_lm(cp) && !is_N(cp);

    // contractions: 's 't 'm 'd (and case), 're 've 'll (and case)
    if c[i] == '\'' && i + 1 < n {
        let a = c[i + 1];
        if matches!(a, 's' | 'S' | 't' | 'T' | 'm' | 'M' | 'd' | 'D') {
            return i + 2;
        }
        if i + 2 < n {
            let b = c[i + 2];
            if (a == 'r' || a == 'R') && (b == 'e' || b == 'E') {
                return i + 3;
            }
            if (a == 'v' || a == 'V') && (b == 'e' || b == 'E') {
                return i + 3;
            }
            if (a == 'l' || a == 'L') && (b == 'l' || b == 'L') {
                return i + 3;
            }
        }
    }
    // letter run, with an optional single non-crlf non-letter non-digit prefix
    {
        let mut k = i;
        if !is_crlf(c[i]) && !is_L(c[i]) && !is_N(c[i]) && i + 1 < n && is_lm(c[i + 1]) {
            k = i + 1;
        }
        if k < n && is_lm(c[k]) {
            while k < n && is_lm(c[k]) {
                k += 1;
            }
            return k;
        }
    }
    // a single digit (digits are one piece each)
    if is_N(c[i]) {
        return i + 1;
    }
    // "other" run (anything not whitespace/letter/mark/digit), with an optional
    // leading space and trailing crlf
    {
        let mut k = i;
        if c[i] == ' ' && i + 1 < n && is_other(c[i + 1]) {
            k = i + 1;
        }
        if k < n && is_other(c[k]) {
            while k < n && is_other(c[k]) {
                k += 1;
            }
            while k < n && is_crlf(c[k]) {
                k += 1;
            }
            return k;
        }
    }
    // whitespace: up to and including the last crlf in the run, else the run
    // minus its final character (the regex's negative-lookahead arm), else the
    // whole run at end of text
    let mut w = i;
    while w < n && is_S(c[w]) {
        w += 1;
    }
    if w == i {
        return i + 1;
    }
    for k in (i + 1..=w).rev() {
        if is_crlf(c[k - 1]) {
            return k;
        }
    }
    if w == n {
        return w;
    }
    if w - i >= 2 {
        return w - 1;
    }
    w
}

impl Tokenizer {
    /// Build from a GGUF file's tokenizer metadata. `pre` must be "qwen4"
    /// (ignore_merges on) or "qwen35" (off); both use the qwen35 split rule.
    pub fn from_gguf(g: &GgufFile) -> Result<Self, TokenizerError> {
        let model = g
            .meta()
            .get_str("tokenizer.ggml.model")
            .ok_or_else(|| TokenizerError("tokenizer.ggml.model missing".into()))?;
        if model != "gpt2" {
            return Err(TokenizerError(format!(
                "expected byte-level BPE (model 'gpt2'), got {:?}",
                model
            )));
        }
        let pre = g
            .meta()
            .get_str("tokenizer.ggml.pre")
            .ok_or_else(|| TokenizerError("tokenizer.ggml.pre missing".into()))?;
        let ignore_merges = match pre {
            "qwen4" => true,
            "qwen35" => false,
            other => {
                return Err(TokenizerError(format!(
                    "unsupported tokenizer.ggml.pre {:?} (only qwen4/qwen35)",
                    other
                )))
            }
        };

        let tokens: Vec<String> = g
            .meta()
            .arr_str("tokenizer.ggml.tokens")
            .ok_or_else(|| TokenizerError("tokenizer.ggml.tokens missing".into()))?
            .into_iter()
            .map(String::from)
            .collect();
        let merges: Vec<String> = g
            .meta()
            .arr_str("tokenizer.ggml.merges")
            .ok_or_else(|| TokenizerError("tokenizer.ggml.merges missing".into()))?
            .into_iter()
            .map(String::from)
            .collect();
        let types: Vec<i64> = g
            .meta()
            .arr_int("tokenizer.ggml.token_type")
            .ok_or_else(|| TokenizerError("tokenizer.ggml.token_type missing".into()))?;
        if types.len() != tokens.len() {
            return Err(TokenizerError(format!(
                "token_type has {} entries but tokens has {}",
                types.len(),
                tokens.len()
            )));
        }

        // id map (duplicate tokens would make ids non-injective)
        let mut ids: HashMap<String, u32> = HashMap::with_capacity(tokens.len() * 2);
        for (i, t) in tokens.iter().enumerate() {
            if ids.insert(t.clone(), i as u32).is_some() {
                return Err(TokenizerError(format!("duplicate vocab entry at id {}", i)));
            }
        }

        // GPT-2 byte-level alphabet
        let mut byte_to_cp = [0u32; 256];
        for (b, slot) in byte_to_cp.iter_mut().enumerate() {
            *slot = byte_cp(b as u8);
        }
        let mut cp_to_byte = [-1i16; 512];
        for (b, &cp32) in byte_to_cp.iter().enumerate() {
            let cp = cp32 as usize;
            if cp < 512 {
                cp_to_byte[cp] = b as i16;
            }
        }
        // every single-byte token must exist in the vocab (GPT-2 property)
        let mut byte_to_id = [u32::MAX; 256];
        for b in 0..256usize {
            let ch = char::from_u32(byte_to_cp[b])
                .ok_or_else(|| TokenizerError(format!("bad mapped cp for byte {}", b)))?;
            let mut s = [0u8; 4];
            let s = ch.encode_utf8(&mut s);
            match ids.get(s) {
                Some(&id) => byte_to_id[b] = id,
                None => {
                    return Err(TokenizerError(format!(
                        "byte {} maps to U+{:04X} which is not a vocab entry",
                        b, byte_to_cp[b]
                    )))
                }
            }
        }

        // merges: rank = list index; a, b and the concatenation must all be in
        // the vocab; keys unique (the reference raises on any of these)
        let mut merge_map: HashMap<(u32, u32), (u32, u32)> =
            HashMap::with_capacity(merges.len() * 2);
        for (rank, m) in merges.iter().enumerate() {
            let sp = m
                .find(' ')
                .ok_or_else(|| TokenizerError(format!("merge {} is not a pair: {:?}", rank, m)))?;
            let (a, b) = (&m[..sp], &m[sp + 1..]);
            if a.is_empty() || b.is_empty() || b.contains(' ') {
                return Err(TokenizerError(format!(
                    "merge {} is not a pair: {:?}",
                    rank, m
                )));
            }
            let ia = *ids.get(a).ok_or_else(|| {
                TokenizerError(format!(
                    "merge {} names a token outside the vocabulary",
                    rank
                ))
            })?;
            let ib = *ids.get(b).ok_or_else(|| {
                TokenizerError(format!(
                    "merge {} names a token outside the vocabulary",
                    rank
                ))
            })?;
            let mut ab = String::with_capacity(a.len() + b.len());
            ab.push_str(a);
            ab.push_str(b);
            let iab = *ids.get(&ab).ok_or_else(|| {
                TokenizerError(format!("merge {} result is outside the vocabulary", rank))
            })?;
            if merge_map.insert((ia, ib), (rank as u32, iab)).is_some() {
                return Err(TokenizerError(format!("duplicate merge at rank {}", rank)));
            }
        }

        // special-token matchers by token type: 3 = CONTROL, 4 = USER_DEFINED
        let mut always = SpecialMatcher::default();
        let mut special = SpecialMatcher::default();
        let token_types: Vec<u8> = types
            .iter()
            .map(|&t| t.clamp(0, u8::MAX as i64) as u8)
            .collect();
        for (i, &ty) in token_types.iter().enumerate() {
            if ty == 3 || ty == 4 {
                special.insert(&tokens[i], i as u32);
                if ty == 4 {
                    always.insert(&tokens[i], i as u32);
                }
            }
        }

        Ok(Tokenizer {
            tokens,
            ids,
            merge_map,
            token_types,
            always,
            special,
            byte_to_id,
            byte_to_cp,
            cp_to_byte,
            ignore_merges,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    pub fn token_str(&self, id: u32) -> Option<&str> {
        self.tokens.get(id as usize).map(|s| s.as_str())
    }

    pub fn token_type(&self, id: u32) -> Option<u8> {
        self.token_types.get(id as usize).copied()
    }

    /// The raw UTF-8 bytes of one token (specials: their literal string;
    /// others: the inverse byte mapping applied per character).
    pub fn token_bytes(&self, id: u32) -> Result<Vec<u8>, TokenizerError> {
        let s = self
            .token_str(id)
            .ok_or_else(|| TokenizerError(format!("token id {} outside the vocabulary", id)))?;
        let ty = self.token_type(id).unwrap_or(1);
        if ty == 3 || ty == 4 {
            return Ok(s.as_bytes().to_vec());
        }
        let mut out = Vec::with_capacity(s.len());
        for ch in s.chars() {
            let u = ch as u32;
            let b = if u < 512 {
                self.cp_to_byte[u as usize]
            } else {
                -1
            };
            if b < 0 {
                return Err(TokenizerError(format!(
                    "token {} contains a character outside the byte alphabet: {:?}",
                    id, ch
                )));
            }
            out.push(b as u8);
        }
        Ok(out)
    }

    /// Decode token ids to a UTF-8 string (lossy on invalid sequences, like
    /// the reference's `errors="replace"`).
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes: Vec<u8> = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            if let Ok(b) = self.token_bytes(id) {
                bytes.extend_from_slice(&b);
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// Decode strictly: error if the byte stream is not valid UTF-8.
    pub fn decode_strict(&self, ids: &[u32]) -> Result<String, TokenizerError> {
        let mut bytes: Vec<u8> = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            bytes.extend_from_slice(&self.token_bytes(id)?);
        }
        String::from_utf8(bytes).map_err(|e| TokenizerError(format!("decode: {}", e)))
    }

    /// Byte-map a byte slice to its BPE-alphabet string (one char per byte).
    fn map_bytes(&self, bytes: &[u8]) -> String {
        let mut s = String::with_capacity(bytes.len());
        for &b in bytes {
            let ch =
                char::from_u32(self.byte_to_cp[b as usize]).expect("mapped code points are valid");
            s.push(ch);
        }
        s
    }

    /// Encode `text` to token ids. With `allow_special`, type-3 CONTROL
    /// literals are matched as whole tokens; type-4 literals always are.
    pub fn encode(&self, text: &str, allow_special: bool) -> Result<Vec<u32>, TokenizerError> {
        let mut out = Vec::new();
        if text.is_empty() {
            return Ok(out);
        }
        let matcher = if allow_special {
            &self.special
        } else {
            &self.always
        };
        if matcher.is_empty() {
            self.encode_plain(text, &mut out)?;
        } else {
            self.encode_matching(text, matcher, &mut out)?;
        }
        Ok(out)
    }

    /// Encode text between special-literal matches; gaps go through the plain
    /// path (matches never cross, so nothing spans a boundary).
    fn encode_matching(
        &self,
        text: &str,
        matcher: &SpecialMatcher,
        out: &mut Vec<u32>,
    ) -> Result<(), TokenizerError> {
        let n = text.len();
        let mut seg_start = 0usize;
        let mut pos = 0usize;
        while pos < n {
            if let Some((end, id)) = matcher.match_at(text, pos) {
                self.encode_plain(&text[seg_start..pos], out)?;
                out.push(id);
                seg_start = end;
                pos = end;
            } else {
                pos += 1;
                while pos < n && !text.is_char_boundary(pos) {
                    pos += 1;
                }
            }
        }
        if seg_start < n {
            self.encode_plain(&text[seg_start..], out)?;
        }
        Ok(())
    }

    /// Split into pre-tokenizer pieces and BPE each one.
    fn encode_plain(&self, text: &str, out: &mut Vec<u32>) -> Result<(), TokenizerError> {
        if text.is_empty() {
            return Ok(());
        }
        let cps: Vec<char> = text.chars().collect();
        // byte offset of each code-point index, plus the end
        let mut offs: Vec<usize> = Vec::with_capacity(cps.len() + 1);
        let mut o = 0;
        for &ch in &cps {
            offs.push(o);
            o += ch.len_utf8();
        }
        offs.push(o);

        let mut i = 0;
        while i < cps.len() {
            let j = match_pre_at(&cps, i);
            let (bs, be) = (offs[i], offs[j]);
            self.bpe_piece(&text[bs..be], out)?;
            i = j;
        }
        Ok(())
    }

    /// BPE one pre-tokenizer piece (raw UTF-8 bytes).
    fn bpe_piece(&self, piece: &str, out: &mut Vec<u32>) -> Result<(), TokenizerError> {
        let bytes = piece.as_bytes();
        if bytes.is_empty() {
            return Ok(());
        }
        if self.ignore_merges {
            let mapped = self.map_bytes(bytes);
            if let Some(&id) = self.ids.get(mapped.as_str()) {
                out.push(id);
                return Ok(());
            }
        }
        if bytes.len() == 1 {
            let id = self.byte_to_id[bytes[0] as usize];
            if id != u32::MAX {
                out.push(id);
            }
            return Ok(());
        }

        let n = bytes.len();
        let mut sym: Vec<u32> = bytes.iter().map(|&b| self.byte_to_id[b as usize]).collect();
        if n <= 64 {
            self.bpe_scan(&mut sym);
        } else {
            self.bpe_heap(&mut sym);
        }
        // both BPE variants leave `sym` compacted with all ids valid
        out.extend_from_slice(&sym);
        Ok(())
    }

    /// Linear-scan BPE (pieces up to 64 symbols): repeatedly merge the
    /// adjacent pair with the lowest rank; strict `<` keeps the leftmost of
    /// equal ranks.
    fn bpe_scan(&self, sym: &mut Vec<u32>) {
        loop {
            let mut best: Option<(usize, u32, u32)> = None; // (i, rank, merged)
            for i in 0..sym.len().saturating_sub(1) {
                if let Some(&(rank, merged)) = self.merge_map.get(&(sym[i], sym[i + 1])) {
                    if best.as_ref().is_none_or(|(_, r, _)| rank < *r) {
                        best = Some((i, rank, merged));
                    }
                }
            }
            match best {
                Some((i, _, merged)) => {
                    sym[i] = merged;
                    sym.remove(i + 1);
                }
                None => break,
            }
        }
    }

    /// Heap BPE (long pieces): min-heap keyed (rank, position, left, right);
    /// a popped pair whose symbols have since merged is stale and skipped.
    /// Same merge order as `bpe_scan`.
    fn bpe_heap(&self, sym: &mut Vec<u32>) {
        use std::cmp::Reverse;
        use std::collections::BinaryHeap;

        let n = sym.len();
        let mut nxt: Vec<i32> = Vec::with_capacity(n);
        let mut prv: Vec<i32> = Vec::with_capacity(n);
        for i in 0..n {
            nxt.push(if i + 1 < n { (i + 1) as i32 } else { -1 });
            prv.push(if i == 0 { -1 } else { (i - 1) as i32 });
        }
        /// Heap entry: (rank, position, left symbol, right symbol, merged id)
        type HeapEntry = (u32, i32, u32, u32, u32);
        let mut heap: BinaryHeap<Reverse<HeapEntry>> = BinaryHeap::with_capacity(n);
        for i in 0..n - 1 {
            if let Some(&(rank, merged)) = self.merge_map.get(&(sym[i], sym[i + 1])) {
                heap.push(Reverse((rank, i as i32, sym[i], sym[i + 1], merged)));
            }
        }
        while let Some(Reverse((_, i, left, right, merged))) = heap.pop() {
            let i = i as usize;
            let j = nxt[i];
            if sym[i] != left || j < 0 || sym[j as usize] != right {
                continue; // stale
            }
            sym[i] = merged;
            sym[j as usize] = u32::MAX; // gone
            let k = nxt[j as usize];
            nxt[i] = k;
            if k >= 0 {
                let k = k as usize;
                prv[k] = i as i32;
                if let Some(&(r2, m2)) = self.merge_map.get(&(sym[i], sym[k])) {
                    heap.push(Reverse((r2, i as i32, sym[i], sym[k], m2)));
                }
            }
            let p = prv[i];
            if p >= 0 {
                let p = p as usize;
                if let Some(&(r2, m2)) = self.merge_map.get(&(sym[p], sym[i])) {
                    heap.push(Reverse((r2, p as i32, sym[p], sym[i], m2)));
                }
            }
        }
        // compact survivors to the front so the caller's walk sees them
        let mut w = 0usize;
        for i in 0..sym.len() {
            let r = sym[i];
            if r != u32::MAX {
                sym[w] = r;
                w += 1;
            }
        }
        sym.truncate(w);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_alphabet_matches_gpt2() {
        // space (0x20) is the 33rd non-kept byte -> 256+32 = 288 = U+0120
        assert_eq!(crate::tokenizer::byte_cp(0x20), 0x120);
        // newline (0x0a) -> 256+10 = 266 = U+010A
        assert_eq!(crate::tokenizer::byte_cp(0x0a), 0x10a);
        // printable ASCII maps to itself
        assert_eq!(crate::tokenizer::byte_cp(b'A'), b'A' as u32);
        assert_eq!(crate::tokenizer::byte_cp(0x7e), 0x7e);
        // 0x7f is kept-out (first shifted after 0x7e): 256+68 = ... 0x7f is
        // the 66th non-kept byte? count: 0x00..0x20 = 33, 0x7f..0xa0 = 34,
        // 0xad = 1 -> total 68; 0x7f is index 33 -> 256+33 = 289
        assert_eq!(crate::tokenizer::byte_cp(0x7f), 289);
        assert_eq!(crate::tokenizer::byte_cp(0xad), 323);
        assert_eq!(crate::tokenizer::byte_cp(0xff), 0xff);
    }

    #[test]
    fn pre_splitter_pieces() {
        let pieces = |s: &str| -> Vec<String> {
            let cps: Vec<char> = s.chars().collect();
            let mut out = Vec::new();
            let mut i = 0;
            while i < cps.len() {
                let j = match_pre_at(&cps, i);
                out.push(cps[i..j].iter().collect());
                i = j;
            }
            out
        };
        assert_eq!(pieces("hello world"), vec!["hello", " world"]);
        assert_eq!(pieces("Hello, world!"), vec!["Hello", ",", " world", "!"]);
        // contraction attaches to the following letters
        assert_eq!(pieces("don't"), vec!["don", "'t"]);
        assert_eq!(pieces("it's"), vec!["it", "'s"]);
        // digits are single pieces
        assert_eq!(pieces("123"), vec!["1", "2", "3"]);
        // whitespace runs: "a  b" -> the regex's `\s+(?!\S)` arm backtracks
        // one space, then the letter-run arm takes " b" (space prefix)
        assert_eq!(pieces("a  b"), vec!["a", " ", " b"]);
        assert_eq!(pieces("a\n\nb"), vec!["a", "\n\n", "b"]);
        // trailing whitespace at end of text keeps the whole run
        assert_eq!(pieces("ab  "), vec!["ab", "  "]);
        // CJK: letters group into one piece
        assert_eq!(pieces("\u{4f60}\u{597d}"), vec!["\u{4f60}\u{597d}"]);
        // combining mark belongs to the letter run (the \p{M} difference)
        assert_eq!(pieces("e\u{301}x"), vec!["e\u{301}x"]);
    }

    #[test]
    fn special_matcher_longest_first() {
        let mut m = SpecialMatcher::default();
        m.insert("<|im", 1); // shorter, same first byte
        m.insert("<|im_end|>", 2);
        m.insert("<|im_start|>", 3);
        let text = "x<|im_end|>y";
        let (end, id) = m.match_at(text, 1).unwrap();
        assert_eq!((end, id), (11, 2)); // 1 + len("<|im_end|>") == 11
        assert!(m.match_at(text, 0).is_none());
    }
}
