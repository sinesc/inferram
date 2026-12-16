//! WY-form chunked GDN recurrence (plan: dev/plans/gdn-wy-chunk-plan.md).
//!
//! The per-token delta-rule recurrence is a serial chain: each token decays
//! the 128x128 state, applies a rank-1 update and reads it for the output.
//! Unrolled over a sub-chunk of C tokens (c_t = inclusive cumsum of the
//! pre-exp gate, sigma = c_{C-1}, S0 = state at the sub-chunk start) the same
//! recurrence becomes dense matmuls plus one unit-lower-triangular solve -
//! exact in exact arithmetic, only the FP summation order differs (Strata:
//! "the same state and outputs as the token-by-token kernels up to FP32
//! rounding"). Only sub-chunks stay in order (each needs the previous one's
//! state); prep is parallel over sub-chunks, the scan parallel over v-heads.
//!
//! Per v-head h, sub-chunk tokens t = 0..C-1, state layout S[j*st + i]
//! (j = value-dim row, i = key-dim col - the transpose of Strata's W[i,j]):
//!
//!   prep:   gamma_t = c_t
//!           A[t,i] = beta_t exp(gamma_t - gamma_i) (k_t . k_i)   (i < t)
//!           T = (I + A)^-1                     (unit lower triangular)
//!           P[t,i] = exp(gamma_t - gamma_i) (q_t . k_i)          (i <= t)
//!   scan:   SK[j,t] = sum_i S0[j,i] k_t[i]              (S0 . K^T)
//!           Y[t,j]  = beta_t (v_t[j] - exp(gamma_t) SK[j,t])
//!           D       = T . Y
//!           o_t[j]  = exp(gamma_t) (S0 . q_t)[j] + sum_{i<=t} P[t,i] D_i[j]
//!           S_out[j,i] = exp(sigma) S0[j,i]
//!                       + sum_t exp(sigma - gamma_t) k_t[i] D_t[j]
//!
//! Every exponent is <= 0 (t >= i, gates negative), so nothing overflows.
//! k/q are shared across v-heads via h % kh; KK/QK are computed once per
//! k-head, A/T/P per v-head (beta/gamma differ).

/// Scratch for one layer's chunk pass: prep outputs per sub-chunk plus
/// per-v-head scan temporaries. Sized once per `ssm_step_batch` call.
pub struct WyScratch {
    /// gathered k rows per (sub-chunk, k-head): [n_sub * kh * c * st]
    pub kg: Vec<f32>,
    /// gathered q rows: [n_sub * kh * c * st]
    pub qg: Vec<f32>,
    /// inclusive gate cumsum per (sub-chunk, v-head): [n_sub * vh * c]
    pub gamma: Vec<f32>,
    /// T = (I+A)^-1 per (sub-chunk, v-head): [n_sub * vh * c * c]
    pub tinv: Vec<f32>,
    /// P per (sub-chunk, v-head): [n_sub * vh * c * c]
    pub pmat: Vec<f32>,
    /// KK/QK per (sub-chunk, k-head): [n_sub * kh * 2 * c * c]
    pub kkqk: Vec<f32>,
    /// scan temps per v-head: SK [st*c] + QS [st*c] + Y [c*st] + D [c*st]
    /// + O [c*st] + tmp state [st*st]
    pub temps: Vec<f32>,
}

/// Per-v-head scan temp size: 5*c*st + st*st (see WyScratch::temps).
pub fn temp_size(c: usize, st: usize) -> usize {
    5 * c * st + st * st
}

impl WyScratch {
    pub fn new(n_sub: usize, c: usize, kh: usize, vh: usize, st: usize) -> Self {
        WyScratch {
            kg: vec![0.0; n_sub * kh * c * st],
            qg: vec![0.0; n_sub * kh * c * st],
            gamma: vec![0.0; n_sub * vh * c],
            tinv: vec![0.0; n_sub * vh * c * c],
            pmat: vec![0.0; n_sub * vh * c * c],
            kkqk: vec![0.0; n_sub * kh * 2 * c * c],
            temps: vec![0.0; vh * temp_size(c, st)],
        }
    }
}

/// Prep ALL sub-chunks of a layer's chunk in parallel (one task per
/// (sub-chunk, k-head); the v-heads mapping to that k-head get their
/// gamma/A/T/P in the same task, so nothing races).
///
/// `k_all`/`q_all`: [n_sub*c, kh*st] L2-normalized rows (packed per token:
/// all k-heads contiguous). `beta`/`g`: [n_sub*c*vh], pre-exp gate per
/// (token, v-head). `s_off_sub` is unused (scratch is indexed by sub-chunk).
#[allow(clippy::too_many_arguments)]
pub fn gdn_wy_prep_all(
    k_all: &[f32],
    q_all: &[f32],
    beta: &[f32],
    g: &[f32],
    sc: &mut WyScratch,
    n_sub: usize,
    c: usize,
    kh: usize,
    vh: usize,
    st: usize,
) {
    // SAFETY pattern (as ParGdn/ParContribs in model.rs): parallel_for hands
    // out disjoint (sub-chunk, k-head) task ranges and blocks until every
    // callback returned; each task writes only its own scratch slices
    // (kg/qg/gamma/tinv/pmat/kkqk indexed by si/khi) - disjoint across tasks.
    struct ParPrep<'x>(std::cell::UnsafeCell<&'x mut WyScratch>);
    unsafe impl Sync for ParPrep<'_> {}
    let pp = ParPrep(std::cell::UnsafeCell::new(sc));
    let pp = &pp;
    let k_all = &k_all[..n_sub * c * kh * st];
    let q_all = &q_all[..n_sub * c * kh * st];
    let beta = &beta[..n_sub * c * vh];
    let g = &g[..n_sub * c * vh];
    crate::pool::parallel_for(n_sub * kh, 1, &|start, end| {
        let sc = unsafe { &mut *pp.0.get() };
        for task in start..end {
            let si = task / kh;
            let khi = task % kh;
            // gather this k-head's k/q rows (contiguous [c, st])
            for t in 0..c {
                let src = (si * c + t) * kh * st + khi * st;
                let dst = (si * kh + khi) * c * st + t * st;
                sc.kg[dst..dst + st].copy_from_slice(&k_all[src..src + st]);
                sc.qg[dst..dst + st].copy_from_slice(&q_all[src..src + st]);
            }
            // KK = K K^T, QK = Q K^T (per k-head, shared by its v-heads)
            let kkqk = &mut sc.kkqk[(si * kh + khi) * 2 * c * c..(si * kh + khi + 1) * 2 * c * c];
            let (kk, qk) = kkqk.split_at_mut(c * c);
            let kg_h = &sc.kg[(si * kh + khi) * c * st..(si * kh + khi + 1) * c * st];
            let qg_h = &sc.qg[(si * kh + khi) * c * st..(si * kh + khi + 1) * c * st];
            crate::backend::cpu::kernels::matmul_f32(kg_h, kg_h, kk, c, c, st, false, true);
            crate::backend::cpu::kernels::matmul_f32(qg_h, kg_h, qk, c, c, st, false, true);
            // v-heads mapping to this k-head: h % kh == khi
            for h in (khi..vh).step_by(kh) {
                // gamma: inclusive cumsum of the pre-exp gate
                let mut acc = 0.0f32;
                for t in 0..c {
                    acc += g[(si * c + t) * vh + h];
                    sc.gamma[si * vh * c + h * c + t] = acc;
                }
                // A (strictly lower) into tinv, then T = (I+A)^-1
                let ti = &mut sc.tinv[si * vh * c * c + h * c * c..(si * vh + h + 1) * c * c];
                for t in 0..c {
                    let gt = sc.gamma[si * vh * c + h * c + t];
                    let bt = beta[(si * c + t) * vh + h];
                    for i in 0..t {
                        let gi = sc.gamma[si * vh * c + h * c + i];
                        ti[t * c + i] = bt * (gt - gi).exp() * kk[t * c + i];
                    }
                }
                crate::backend::cpu::kernels::tri_inv_unit_lower(ti, c);
                // P (lower incl. diagonal)
                let pm = &mut sc.pmat[si * vh * c * c + h * c * c..(si * vh + h + 1) * c * c];
                for t in 0..c {
                    let gt = sc.gamma[si * vh * c + h * c + t];
                    for i in 0..=t {
                        let gi = sc.gamma[si * vh * c + h * c + i];
                        pm[t * c + i] = (gt - gi).exp() * qk[t * c + i];
                    }
                }
            }
        }
    });
}

/// One scan step: sub-chunk `si` (tokens [si*c, (si+1)*c)) reads the state
/// from `state` (per v-head slice, updated in place for the next sub-chunk)
/// and writes its tokens' outputs into `o_out` ([c * vh * st], row-major by
/// token). Parallel over v-heads (disjoint state/output/temp slices).
///
/// `v_all`: conv output rows with row stride `v_stride`; the v region of
/// token t starts at `t * v_stride + v_off` (v-head h: `+ h * st`).
/// `beta`: [n_sub*c*vh] sigmoided. `qscale` = 1/sqrt(st) (output scaling).
#[allow(clippy::too_many_arguments)]
pub fn gdn_wy_scan_step(
    state: &mut [f32],
    o_out: &mut [f32],
    v_all: &[f32],
    v_off: usize,
    v_stride: usize,
    beta: &[f32],
    sc: &mut WyScratch,
    si: usize,
    c: usize,
    kh: usize,
    vh: usize,
    st: usize,
    qscale: f32,
) {
    // SAFETY (ParGdn pattern): parallel_for hands out disjoint head ranges
    // and blocks until every callback returned; head h touches only
    // state[h*st*st..], o_out rows [h*st..], temps[h*temp_size..].
    struct ParScan<'x> {
        state: std::cell::UnsafeCell<&'x mut [f32]>,
        o_out: std::cell::UnsafeCell<&'x mut [f32]>,
        sc: std::cell::UnsafeCell<&'x mut WyScratch>,
    }
    unsafe impl Sync for ParScan<'_> {}
    let ps = ParScan {
        state: std::cell::UnsafeCell::new(state),
        o_out: std::cell::UnsafeCell::new(o_out),
        sc: std::cell::UnsafeCell::new(sc),
    };
    let ps = &ps;
    crate::pool::parallel_for(vh, 1, &|start, end| {
        let state = unsafe { &mut *ps.state.get() };
        let o_out = unsafe { &mut *ps.o_out.get() };
        let sc = unsafe { &mut *ps.sc.get() };
        let tsz = temp_size(c, st);
        for h in start..end {
            let khi = h % kh;
            let kg_h = &sc.kg[(si * kh + khi) * c * st..(si * kh + khi + 1) * c * st];
            let qg_h = &sc.qg[(si * kh + khi) * c * st..(si * kh + khi + 1) * c * st];
            let gam = &sc.gamma[si * vh * c + h * c..si * vh * c + (h + 1) * c];
            let ti = &sc.tinv[si * vh * c * c + h * c * c..(si * vh + h + 1) * c * c];
            let pm = &sc.pmat[si * vh * c * c + h * c * c..(si * vh + h + 1) * c * c];
            let s = &mut state[h * st * st..(h + 1) * st * st];
            let tp = &mut sc.temps[h * tsz..(h + 1) * tsz];
            let (sk, rest) = tp.split_at_mut(st * c);
            let (qs, rest) = rest.split_at_mut(st * c);
            let (y, rest) = rest.split_at_mut(c * st);
            let (d, rest) = rest.split_at_mut(c * st);
            let (o, tmp) = rest.split_at_mut(c * st);
            // SK = S0 . K^T  ([st, c]: SK[j*c + t])
            crate::backend::cpu::kernels::matmul_f32(s, kg_h, sk, st, c, st, false, true);
            // Y[t,j] = beta_t (v_t[j] - exp(gamma_t) SK[j,t])
            for t in 0..c {
                let bt = beta[(si * c + t) * vh + h];
                let eg = gam[t].exp();
                let vrow = &v_all[(si * c + t) * v_stride + v_off + h * st
                    ..(si * c + t) * v_stride + v_off + (h + 1) * st];
                for j in 0..st {
                    y[t * st + j] = bt * (vrow[j] - eg * sk[j * c + t]);
                }
            }
            // D = T . Y
            crate::backend::cpu::kernels::matmul_f32(ti, y, d, c, st, c, false, false);
            // QS = S0 . Q^T
            crate::backend::cpu::kernels::matmul_f32(s, qg_h, qs, st, c, st, false, true);
            // O = P . D
            crate::backend::cpu::kernels::matmul_f32(pm, d, o, c, st, c, false, false);
            // o_t = (O + exp(gamma_t) QS) * qscale
            for t in 0..c {
                let eg = gam[t].exp();
                let orow = &mut o_out[t * vh * st + h * st..t * vh * st + (h + 1) * st];
                for j in 0..st {
                    orow[j] = (o[t * st + j] + eg * qs[j * c + t]) * qscale;
                }
            }
            // S_out = exp(sigma) S0 + WD^T . K, WD[t,j] = exp(sigma-gamma_t) D[t,j]
            let sigma = gam[c - 1];
            let es = sigma.exp();
            for t in 0..c {
                let w = (sigma - gam[t]).exp();
                for j in 0..st {
                    y[t * st + j] = w * d[t * st + j];
                }
            }
            crate::backend::cpu::kernels::matmul_f32(y, kg_h, tmp, st, st, c, true, false);
            for (sv, tv) in s.iter_mut().zip(tmp.iter()) {
                *sv = es * *sv + *tv;
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Reference per-token recurrence (the verified production math), one
    /// v-head, c tokens. q/k/v/beta/g per token; state in place; o rows out.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn ref_step(
        s: &mut [f32],
        o: &mut [f32],
        q: &[f32],
        k: &[f32],
        v: &[f32],
        beta: &[f32],
        g: &[f32],
        c: usize,
        st: usize,
        qscale: f32,
    ) {
        for t in 0..c {
            let decay = g[t].exp();
            for x in s.iter_mut() {
                *x *= decay;
            }
            let bt = beta[t];
            let mut d = vec![0.0f32; st];
            for j in 0..st {
                let row = &s[j * st..(j + 1) * st];
                let mut sk = 0.0f32;
                for i in 0..st {
                    sk += row[i] * k[t * st + i];
                }
                d[j] = (v[t * st + j] - sk) * bt;
            }
            for j in 0..st {
                let row = &mut s[j * st..(j + 1) * st];
                for i in 0..st {
                    row[i] += k[t * st + i] * d[j];
                }
            }
            for j in 0..st {
                let row = &s[j * st..(j + 1) * st];
                let mut oj = 0.0f32;
                for i in 0..st {
                    oj += row[i] * q[t * st + i];
                }
                o[t * st + j] = oj * qscale;
            }
        }
    }

    pub(crate) fn norm(x: &mut [f32]) {
        let s2: f32 = x.iter().map(|v| v * v).sum();
        let inv = 1.0 / (s2 + 1e-6).sqrt();
        for v in x.iter_mut() {
            *v *= inv;
        }
    }

    /// WY prep+scan vs the per-token reference on bounded (realistic-scale)
    /// random inputs: L2-normalized q/k, small v/beta, decaying gates, small
    /// initial state - the regime the real model lives in, where the state
    /// stays O(1) and per-element relative error is meaningful. (With
    /// unconstrained random data the delta-rule state diverges to |S| ~ 1e5+
    /// and FP cancellation makes per-element parity meaningless - observed
    /// while developing this test.)
    #[test]
    fn wy_matches_reference() {
        let st = 128usize;
        let kh = 16usize;
        let vh = 32usize;
        let mut seed = 0xDEADBEEFu64;
        let mut rnd = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (seed >> 33) as f32 / 8388608.0 - 1.0
        };
        // uniform sub-chunks only: production keeps the per-token loop for
        // any remainder (b % C tokens), so partial WY sub-chunks never occur
        for &(c, n_sub) in &[(32usize, 4usize), (64, 3), (16, 2), (32, 8)] {
            let tail = 0usize;
            let t_total = c * n_sub + tail;
            let mut state = vec![0.0f32; vh * st * st];
            for x in state.iter_mut() {
                *x = rnd() * 0.01;
            }
            let mut k_all = vec![0.0f32; t_total * kh * st];
            for x in k_all.iter_mut() {
                *x = rnd();
            }
            let mut q_all = vec![0.0f32; t_total * kh * st];
            for x in q_all.iter_mut() {
                *x = rnd();
            }
            for t in 0..t_total {
                for h in 0..kh {
                    let r = &mut k_all[(t * kh + h) * st..(t * kh + h + 1) * st];
                    norm(r);
                    let r = &mut q_all[(t * kh + h) * st..(t * kh + h + 1) * st];
                    norm(r);
                }
            }
            let mut v_all = vec![0.0f32; t_total * vh * st];
            for x in v_all.iter_mut() {
                *x = rnd() * 0.3;
            }
            let mut beta = vec![0.0f32; t_total * vh];
            for x in beta.iter_mut() {
                *x = 0.05 + 0.45 * ((rnd() + 1.0) / 2.0);
            }
            let mut g = vec![0.0f32; t_total * vh];
            for x in g.iter_mut() {
                *x = -0.05 - 0.5 * ((rnd() + 1.0) / 2.0);
            }
            let qscale = 1.0 / (st as f32).sqrt();

            // reference: per token, per v-head
            let mut ref_state = state.clone();
            let mut ref_o = vec![0.0f32; t_total * vh * st];
            for t in 0..t_total {
                for h in 0..vh {
                    let khi = h % kh;
                    let q = &q_all[(t * kh + khi) * st..(t * kh + khi + 1) * st];
                    let k = &k_all[(t * kh + khi) * st..(t * kh + khi + 1) * st];
                    let v = &v_all[t * vh * st + h * st..t * vh * st + (h + 1) * st];
                    ref_step(
                        &mut ref_state[h * st * st..(h + 1) * st * st],
                        &mut ref_o[t * vh * st + h * st..t * vh * st + (h + 1) * st],
                        q,
                        k,
                        v,
                        &beta[t * vh + h..t * vh + h + 1],
                        &g[t * vh + h..t * vh + h + 1],
                        1,
                        st,
                        qscale,
                    );
                }
            }

            // WY: prep sub-chunks (tail handled as a final partial sub-chunk),
            // then scan serially
            let mut sc = WyScratch::new(n_sub, c, kh, vh, st);
            gdn_wy_prep_all(&k_all, &q_all, &beta, &g, &mut sc, n_sub, c, kh, vh, st);
            let mut wy_o = vec![0.0f32; t_total * vh * st];
            for si in 0..n_sub {
                gdn_wy_scan_step(
                    &mut state,
                    &mut wy_o[si * c * vh * st..(si + 1) * c * vh * st],
                    &v_all,
                    0,
                    vh * st,
                    &beta,
                    &mut sc,
                    si,
                    c,
                    kh,
                    vh,
                    st,
                    qscale,
                );
            }

            // sound per-element metric: rel to max(|ref|, 1% of global max)
            let gmax_s = ref_state.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
            let gmax_o = ref_o.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
            let ds = 0.01 * gmax_s;
            let do_ = 0.01 * gmax_o;
            let mut ms = 0.0f32;
            for i in 0..state.len() {
                ms = ms.max((state[i] - ref_state[i]).abs() / (ref_state[i].abs().max(ds)));
            }
            let mut mo = 0.0f32;
            for i in 0..wy_o.len() {
                mo = mo.max((wy_o[i] - ref_o[i]).abs() / (ref_o[i].abs().max(do_)));
            }
            // Threshold 1e-2: WY vs per-token differ only in FP summation
            // order, but the max over ~1.3M error variables has heavy tails
            // (cancellation through the triangular solve and the P.D sums):
            // observed 4e-5 .. 3e-3 across random draws. A systematic bug
            // (e.g. the stale-temp accumulation bug found in development)
            // shows >= 1e-1 - an order of magnitude above. The real parity
            // standard is the token-exact goldens, not this unit test.
            assert!(
                ms < 1e-2 && mo < 1e-2,
                "c={c} n_sub={n_sub} tail={tail}: state rel {ms:.2e}, output rel {mo:.2e}"
            );
            eprintln!(
                "c={c} n_sub={n_sub} tail={tail}: state rel {ms:.2e}, output rel {mo:.2e} OK"
            );
        }
    }
}

#[cfg(test)]
mod bench_tests {
    use super::tests::{norm, ref_step};
    use super::*;

    /// Decision gate (plan G3.1): WY prep+scan vs the per-token recurrence
    /// at production scale, both parallel over v-heads like production.
    /// Run explicitly:
    ///   cargo test --release --lib gdn_wy_bench -- --ignored --nocapture
    /// Gate: >= 2x faster (else stop and report before wiring it in).
    #[test]
    #[ignore]
    fn gdn_wy_bench() {
        let st = 128usize;
        let kh = 16usize;
        let vh = 32usize;
        let t_total = 2048usize;
        let mut seed = 0xCAFEF00Du64;
        let mut rnd = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (seed >> 33) as f32 / 8388608.0 - 1.0
        };
        let state0: Vec<f32> = (0..vh * st * st).map(|_| rnd() * 0.01).collect();
        let mut k_all = vec![0.0f32; t_total * kh * st];
        for x in k_all.iter_mut() {
            *x = rnd();
        }
        let mut q_all = vec![0.0f32; t_total * kh * st];
        for x in q_all.iter_mut() {
            *x = rnd();
        }
        for t in 0..t_total {
            for h in 0..kh {
                let r = &mut k_all[(t * kh + h) * st..(t * kh + h + 1) * st];
                norm(r);
                let r = &mut q_all[(t * kh + h) * st..(t * kh + h + 1) * st];
                norm(r);
            }
        }
        let v_all: Vec<f32> = (0..t_total * vh * st).map(|_| rnd() * 0.3).collect();
        let beta: Vec<f32> = (0..t_total * vh)
            .map(|_| 0.05 + 0.45 * ((rnd() + 1.0) / 2.0))
            .collect();
        let g: Vec<f32> = (0..t_total * vh)
            .map(|_| -0.05 - 0.5 * ((rnd() + 1.0) / 2.0))
            .collect();
        let qscale = 1.0 / (st as f32).sqrt();

        // ---- per-token reference: production structure (parallel_for over
        // v-heads per token; recurrence only - conv/norm are batched in the
        // WY path and excluded from both sides here)
        let mut ref_state = state0.clone();
        let mut ref_o = vec![0.0f32; vh * st];
        // SAFETY (ParGdn pattern): disjoint head slices, parallel_for blocks.
        struct ParRef<'x> {
            state: std::cell::UnsafeCell<&'x mut [f32]>,
            out: std::cell::UnsafeCell<&'x mut [f32]>,
        }
        unsafe impl Sync for ParRef<'_> {}
        let t0 = std::time::Instant::now();
        for t in 0..t_total {
            // per-token reborrow (as production does inside its layer loop)
            let par = ParRef {
                state: std::cell::UnsafeCell::new(&mut ref_state[..]),
                out: std::cell::UnsafeCell::new(&mut ref_o[..]),
            };
            let par = &par;
            crate::pool::parallel_for(vh, 1, &|start, end| {
                let s_all: &mut [f32] = unsafe { &mut *par.state.get() };
                let o_all: &mut [f32] = unsafe { &mut *par.out.get() };
                for h in start..end {
                    let khi = h % kh;
                    ref_step(
                        &mut s_all[h * st * st..(h + 1) * st * st],
                        &mut o_all[h * st..(h + 1) * st],
                        &q_all[(t * kh + khi) * st..(t * kh + khi + 1) * st],
                        &k_all[(t * kh + khi) * st..(t * kh + khi + 1) * st],
                        &v_all[t * vh * st + h * st..t * vh * st + (h + 1) * st],
                        &beta[t * vh + h..t * vh + h + 1],
                        &g[t * vh + h..t * vh + h + 1],
                        1,
                        st,
                        qscale,
                    );
                }
            });
        }
        let ref_ms = t0.elapsed().as_secs_f64() * 1e3;

        // ---- WY: prep all sub-chunks, then scan serially
        for &c in &[32usize, 64] {
            let n_sub = t_total / c;
            let mut state = state0.clone();
            let mut wy_o = vec![0.0f32; t_total * vh * st];
            let mut sc = WyScratch::new(n_sub, c, kh, vh, st);
            // warmup (pool spin-up, page faults)
            gdn_wy_prep_all(&k_all, &q_all, &beta, &g, &mut sc, n_sub, c, kh, vh, st);
            for si in 0..n_sub {
                gdn_wy_scan_step(
                    &mut state,
                    &mut wy_o[si * c * vh * st..(si + 1) * c * vh * st],
                    &v_all,
                    0,
                    vh * st,
                    &beta,
                    &mut sc,
                    si,
                    c,
                    kh,
                    vh,
                    st,
                    qscale,
                );
            }
            let t0 = std::time::Instant::now();
            gdn_wy_prep_all(&k_all, &q_all, &beta, &g, &mut sc, n_sub, c, kh, vh, st);
            for si in 0..n_sub {
                gdn_wy_scan_step(
                    &mut state,
                    &mut wy_o[si * c * vh * st..(si + 1) * c * vh * st],
                    &v_all,
                    0,
                    vh * st,
                    &beta,
                    &mut sc,
                    si,
                    c,
                    kh,
                    vh,
                    st,
                    qscale,
                );
            }
            let wy_ms = t0.elapsed().as_secs_f64() * 1e3;
            eprintln!(
                "c={c}: per-token {ref_ms:.1} ms, WY {wy_ms:.1} ms -> {:.2}x",
                ref_ms / wy_ms
            );
        }
    }
}
