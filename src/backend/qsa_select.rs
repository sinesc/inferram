//! The QSA cell-selection ordering, shared by both backends.
//!
//! The CPU reference builds a per-cell score vector inside
//! `cpu::model::qsa_score_and_select` and then calls [`select_cells`]; the nvidia
//! backend scores blocks on device, brings the block scores back, and calls
//! [`cells_from_blocks`]. Both end up in the same comparator, so the selected set
//! and its order cannot drift between backends - which matters because a
//! different cell set changes the attention output and can change a sampled
//! token.
//!
//! Ordering: (score descending, cell index ascending) - a strict total order over
//! distinct indices - truncated to `width`, then sorted ascending so the
//! attention loop walks cells in causal order.

/// Top-`width` cells by (score desc, index asc), ties resolved by lower index,
/// result sorted ascending. Requires `1 <= width <= cell_score.len()`.
pub fn select_cells(cell_score: &[f32], width: usize) -> Vec<u32> {
    debug_assert!(width >= 1 && width <= cell_score.len());
    let mut order: Vec<u32> = (0..cell_score.len() as u32).collect();
    order.select_nth_unstable_by(width - 1, |&x, &y| {
        cell_score[y as usize]
            .partial_cmp(&cell_score[x as usize])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(x.cmp(&y))
    });
    order.truncate(width);
    order.sort_unstable();
    order
}

/// Expand per-block scores into the per-cell view and select. `scores` holds
/// `n_cached.div_ceil(r)` block scores (`r` = compress ratio); the last entry may
/// cover the partial tail block and the caller has already applied the reference's
/// `+1e9` tail bias. Every cell inherits its block's score, so a boundary block can
/// be cut mid-way - exactly like the cell-level selection does.
pub fn cells_from_blocks(scores: &[f32], r: usize, n_cached: usize, width: usize) -> Vec<u32> {
    let mut cells = Vec::with_capacity(width);
    let mut order = Vec::new();
    cells_from_blocks_into(scores, r, n_cached, width, &mut cells, &mut order);
    cells
}

/// Map an f32 to a u32 whose unsigned order matches the float order (handles
/// both signs, matching `f32::total_cmp` ordering except NaN payloads).
#[inline]
fn f32_order_key(x: f32) -> u32 {
    let u = x.to_bits();
    if u & 0x8000_0000 != 0 {
        !u
    } else {
        u ^ 0x8000_0000
    }
}

/// Allocation-reusing variant of [`cells_from_blocks`]. `cells` is replaced
/// with the selected ascending cell ids and `order` is scratch space of packed
/// (score, index) keys.
pub fn cells_from_blocks_into(
    scores: &[f32],
    r: usize,
    n_cached: usize,
    width: usize,
    cells: &mut Vec<u32>,
    order: &mut Vec<u64>,
) {
    debug_assert!(r > 0 && width >= 1 && width <= n_cached);
    cells.clear();
    order.clear();
    let nb = scores.len();
    if nb == 0 {
        return;
    }
    let m = width.div_ceil(r);
    if nb > m + 1 {
        // Fast path for the common long-context case (nb >> width/r). Every
        // block except the last contributes exactly r cells, and only the
        // last can be partial. Selecting the boundary block is therefore an
        // order-statistic problem over blocks, not a sort:
        //   - top m blocks suffice unless the partial tail block is among
        //     them and has fewer than `rem` cells;
        //   - in that case top m+1 blocks suffice.
        // Order keys are (inverted f32 score key << 32) | block id, so plain
        // u64 ascending order is the reference (score desc, block id asc).
        let take_blocks = m + 1;
        order.reserve(nb);
        for (b, &s) in scores.iter().enumerate() {
            let sk = u32::MAX - f32_order_key(s);
            order.push(((sk as u64) << 32) | b as u64);
        }
        order.select_nth_unstable(take_blocks - 1);
        // order[take_blocks - 1] is the (m+1)-th smallest key.
        let key_m1 = order[take_blocks - 1];
        let key_m = order[..take_blocks - 1]
            .iter()
            .copied()
            .max()
            .unwrap_or(key_m1);
        let last = nb - 1;
        let last_cells = n_cached - last * r;
        let partial = last_cells < r;
        let rem = width - (m - 1) * r;
        let tail_key = ((u32::MAX - f32_order_key(scores[last])) as u64) << 32 | last as u64;
        let tail_in_top_m = tail_key <= key_m;
        let need_extra = partial && tail_in_top_m && last_cells < rem;
        let (k, boundary_key) = if need_extra {
            (take_blocks, key_m1)
        } else {
            (m, key_m)
        };
        let boundary_id = (boundary_key & 0xFFFF_FFFF) as usize;
        let tail_before_boundary = partial && tail_in_top_m && tail_key < boundary_key;
        let cells_before = if need_extra {
            m * r - (r - last_cells)
        } else if tail_before_boundary {
            (m - 1) * r - (r - last_cells)
        } else {
            (m - 1) * r
        };
        let boundary_take = width - cells_before;
        // Keep exactly top k block ids, sorted ascending so cells are emitted
        // in causal order. Masking to the low 32 bits gives the block id.
        for key in order.iter_mut().take(k) {
            *key &= 0xFFFF_FFFF;
        }
        order.truncate(k);
        order.sort_unstable();
        if cells.capacity() < width {
            cells.reserve(width);
        }
        for &bid in order.iter() {
            let bi = bid as usize;
            let count = if bi == last {
                if bi == boundary_id {
                    boundary_take
                } else {
                    last_cells
                }
            } else if bi == boundary_id {
                boundary_take
            } else {
                r
            };
            let start = (bi * r) as u32;
            for q in 0..count {
                cells.push(start + q as u32);
            }
        }
        return;
    }
    // Small-nb fallback (early selection contexts).
    let take_blocks = nb.min(width.div_ceil(r) + 1);
    order.reserve(nb);
    for (b, &s) in scores.iter().enumerate() {
        let sk = u32::MAX - f32_order_key(s);
        order.push(((sk as u64) << 32) | b as u64);
    }
    if take_blocks < nb {
        order.select_nth_unstable(take_blocks - 1);
        order.truncate(take_blocks);
    }
    order.sort_unstable();
    let last_cells = n_cached - (nb - 1) * r;
    let mut remaining = width;
    let mut boundary_bi = usize::MAX;
    let mut boundary_take = 0usize;
    let mut used = order.len();
    for (idx, &key) in order.iter().enumerate() {
        let bi = (key & 0xFFFF_FFFF) as usize;
        let count = if bi == nb - 1 { last_cells } else { r };
        if count >= remaining {
            boundary_bi = bi;
            boundary_take = remaining;
            used = idx + 1;
            break;
        }
        remaining -= count;
    }
    order.truncate(used);
    for key in order.iter_mut() {
        *key &= 0xFFFF_FFFF;
    }
    order.sort_unstable();
    if cells.capacity() < width {
        cells.reserve(width - cells.len());
    }
    for &key in order.iter() {
        let bi = key as usize;
        let count = if bi == boundary_bi {
            boundary_take
        } else if bi == nb - 1 {
            last_cells
        } else {
            r
        };
        let start = (bi * r) as u32;
        for q in 0..count {
            cells.push(start + q as u32);
        }
    }
}

/// Optional per-selection trace to the file named by INFERRAM_QSA_DUMP: one line per
/// (step, layer) with the block scores and the selected cells. BOTH backends write it
/// in the same format and the same order (layers ascending), so a divergence can be
/// attributed to the selection - or, when the cell lists match, ruled out and read as
/// plain numeric drift.
pub fn dump_selection(pos: usize, n_cached: usize, block_score: &[f32], sel: &[u32]) {
    let Ok(path) = std::env::var("INFERRAM_QSA_DUMP") else {
        return;
    };
    use std::io::Write;
    static OUT: std::sync::OnceLock<std::sync::Mutex<std::io::BufWriter<std::fs::File>>> =
        std::sync::OnceLock::new();
    let out = OUT.get_or_init(|| {
        std::sync::Mutex::new(std::io::BufWriter::new(
            std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(&path)
                .unwrap_or_else(|e| panic!("INFERRAM_QSA_DUMP {path}: {e}")),
        ))
    });
    let mut g = out.lock().unwrap();
    let _ = write!(
        g,
        "pos {pos} n_cached {n_cached} nb {} width {}",
        block_score.len(),
        sel.len()
    );
    for &c in sel {
        let _ = write!(g, " {c}");
    }
    let _ = write!(g, " scores");
    for &v in block_score {
        // 6 decimals: below the level a selection boundary is decided at, and short
        // enough that a long run stays a readable file
        let _ = write!(g, " {v:.6}");
    }
    let _ = writeln!(g);
}

/// Deterministic pseudo-random f32s (no dependency on rand in tests).
#[cfg(test)]
fn lcg(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 40) as f32) / ((1u64 << 24) as f32) - 0.5
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ties_pick_the_lowest_indices() {
        // all scores equal: the budget goes to the first `width` cells
        let scores = vec![0.25f32; 10];
        assert_eq!(select_cells(&scores, 4), vec![0, 1, 2, 3]);
        // and a tie group is entered from the low end (0.9 at index 4 outranks
        // the 0.5 ties, then 1 and 2 fill the budget before 3)
        let scores = vec![1.0, 0.5, 0.5, 0.5, 0.9];
        assert_eq!(select_cells(&scores, 3), vec![0, 1, 4]);
        assert_eq!(select_cells(&scores, 4), vec![0, 1, 2, 4]);
    }

    #[test]
    fn result_is_ascending_and_full_width() {
        let scores = lcg(7, 500);
        let sel = select_cells(&scores, 100);
        assert_eq!(sel.len(), 100);
        assert!(sel.windows(2).all(|w| w[0] < w[1]));
        assert!(sel.iter().all(|&c| (c as usize) < 500));
    }

    #[test]
    fn block_selection_matches_the_cell_view() {
        // the expansion in cells_from_blocks must agree with selecting over a
        // hand-built per-cell array, including the mid-block cut at the boundary
        for &(n, seed) in &[(64u64, 1u64), (2051, 2), (2100, 3), (4096, 4)] {
            let (n, seed) = (n as usize, seed);
            let r = 4usize;
            let nb = n.div_ceil(r);
            let mut scores = lcg(seed, nb);
            // inject duplicate scores so tie handling is exercised
            for i in (0..nb).step_by(7) {
                scores[i] = 0.5;
            }
            let n_cached = nb * r - (nb * r - n);
            let width = n_cached.min(2051);
            let via_blocks = cells_from_blocks(&scores, r, n_cached, width);

            let mut per_cell = vec![0.0f32; n_cached];
            for (b, &s) in scores.iter().enumerate() {
                let lo = (b * r).min(n_cached);
                let hi = ((b + 1) * r).min(n_cached);
                per_cell[lo..hi].fill(s);
            }
            let via_cells = select_cells(&per_cell, width);
            assert_eq!(via_blocks, via_cells, "n={n_cached} width={width}");
        }
    }

    #[test]
    fn tail_block_cells_are_always_selected() {
        // n_cached = 4*k + 3: the tail block has 3 cells; with the reference's
        // +1e9 bias they must all be in, whatever the other scores say
        let r = 4usize;
        let n_cached = 1003usize;
        let nb = n_cached.div_ceil(r);
        let mut scores = lcg(11, nb);
        scores[nb - 1] += 1e9;
        let sel = cells_from_blocks(&scores, r, n_cached, 2051.min(n_cached));
        assert!(sel.contains(&1000));
        assert!(sel.contains(&1001));
        assert!(sel.contains(&1002));
    }

    #[test]
    fn block_select_matches_cell_expansion_with_partial_tail_and_ties() {
        fn expand(scores: &[f32], r: usize, n_cached: usize, width: usize) -> Vec<u32> {
            let mut cell_score = vec![0.0f32; n_cached];
            for (b, &s) in scores.iter().enumerate() {
                let lo = (b * r).min(n_cached);
                let hi = ((b + 1) * r).min(n_cached);
                cell_score[lo..hi].fill(s);
            }
            select_cells(&cell_score, width)
        }
        for &(n, seed) in &[(64usize, 1u64), (2051, 2), (2100, 3), (4096, 4)] {
            let r = 4usize;
            let nb = n.div_ceil(r);
            let mut scores = lcg(seed, nb);
            for i in (0..nb).step_by(5) {
                scores[i] = 0.25;
            }
            let width = n.min(2051);
            let got = cells_from_blocks(&scores, r, n, width);
            let want = expand(&scores, r, n, width);
            assert_eq!(got, want, "n={n}");
        }
        // partial block with tiny count at the selection boundary
        let mut scores: Vec<f32> = (0..600).map(|i| (600 - i) as f32).collect();
        scores[599] = 10000.0;
        let got = cells_from_blocks(&scores, 4, 599 * 4 + 1, 2051);
        let want = {
            let mut cs = vec![0.0f32; 599 * 4 + 1];
            for (b, &s) in scores.iter().enumerate() {
                let lo = (b * 4).min(cs.len());
                let hi = ((b + 1) * 4).min(cs.len());
                cs[lo..hi].fill(s);
            }
            select_cells(&cs, 2051)
        };
        assert_eq!(got, want);
    }

    #[test]
    fn fast_path_matches_cell_expansion_for_partial_tails() {
        fn expand(scores: &[f32], r: usize, n_cached: usize, width: usize) -> Vec<u32> {
            let mut cell_score = vec![0.0f32; n_cached];
            for (b, &s) in scores.iter().enumerate() {
                let lo = (b * r).min(n_cached);
                let hi = ((b + 1) * r).min(n_cached);
                cell_score[lo..hi].fill(s);
            }
            select_cells(&cell_score, width)
        }
        for &n in &[2052usize, 2100, 3001, 4097, 4098, 4099, 8193] {
            for &seed in &[1u64, 2, 3] {
                let r = 4usize;
                let nb = n.div_ceil(r);
                let mut scores = lcg(seed, nb);
                // make ties and occasionally a very high partial tail
                for i in (0..nb).step_by(5) {
                    scores[i] = 0.25;
                }
                if n % r != 0 {
                    scores[nb - 1] += 1e9;
                }
                let width = 2051.min(n);
                let got = cells_from_blocks(&scores, r, n, width);
                let want = expand(&scores, r, n, width);
                assert_eq!(got, want, "n={n} seed={seed}");
            }
        }
    }

    #[test]
    fn width_equal_to_n_cached_is_the_identity() {
        let scores = lcg(13, 40);
        assert_eq!(
            select_cells(&scores, 40),
            (0..40u32).collect::<Vec<_>>(),
            "budget covering every cell must select all of them in order"
        );
    }
}
