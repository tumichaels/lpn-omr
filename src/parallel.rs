//! Selectable multithreading for Construction C.3 (PLAN_MT.md).
//!
//! * [`ExecutionMode::None`] — delegates to the untouched single-threaded
//!   functions in [`crate::lhe`] (no Rayon pool is entered).
//! * [`ExecutionMode::Level1`] — coarse-grained: parallel over the `tau`
//!   ciphertexts (`enc_batch`), the `t + 1` lincomb columns, the `t` `E1`
//!   slots, and all `t * q` `(slot, mu)` forward walks of `Shrink` / `Dec`.
//! * [`ExecutionMode::Level2`] — as `Level1` for Enc / lincomb / `E1`, but the
//!   `t * q` forward walks run one after another, each searched by every
//!   worker in chunks ([`crate::walk::parallel_batched`]).
//!
//! Every mode yields bit-for-bit identical ciphertexts, outputs and
//! `AbortReason`s: results are joined in index order and abort checks are
//! replayed slot by slot exactly as in sequential `Shrink`.

use curve25519_dalek::constants::RISTRETTO_BASEPOINT_POINT;
use curve25519_dalek::ristretto::RistrettoPoint;
use curve25519_dalek::scalar::Scalar;
use rayon::ThreadPool;
use rayon::prelude::*;

use crate::affine::AffineFunction;
use crate::lhe::{
    self, AbortReason, CompressedCiphertext, DecError, EvalKey, EvalPoints, FreshCiphertext,
    SecretKey,
};
use crate::prf::PrfOracle;
use crate::walk::parallel_batched::{DEFAULT_CHUNK_SIZE, parallel_batched_find_first_hit};
use crate::walk::{WalkBackend, WalkStats};

/// How `Enc` / `Eval` / `Dec` are executed.
#[derive(Clone, Copy, Debug)]
pub enum ExecutionMode<'a> {
    /// Existing single-threaded path.
    None,
    /// Coarse-grained cross-walk parallelism.
    Level1 { pool: &'a ThreadPool },
    /// Intra-walk chunked parallelism (`chunk_size >= 1`).
    Level2 { pool: &'a ThreadPool, chunk_size: u64 },
}

impl<'a> ExecutionMode<'a> {
    /// `Level2` with the default chunk size (8192).
    pub fn level2(pool: &'a ThreadPool) -> Self {
        ExecutionMode::Level2 { pool, chunk_size: DEFAULT_CHUNK_SIZE }
    }

    pub fn pool(&self) -> Option<&'a ThreadPool> {
        match *self {
            ExecutionMode::None => None,
            ExecutionMode::Level1 { pool } | ExecutionMode::Level2 { pool, .. } => Some(pool),
        }
    }

    pub fn name(&self) -> &'static str {
        match self {
            ExecutionMode::None => "none",
            ExecutionMode::Level1 { .. } => "level1",
            ExecutionMode::Level2 { .. } => "level2",
        }
    }

    /// Worker count (1 for `None`).
    pub fn threads(&self) -> usize {
        self.pool().map_or(1, |p| p.current_num_threads())
    }

    /// Chunk size (`Level2` only).
    pub fn chunk_size(&self) -> Option<u64> {
        match *self {
            ExecutionMode::Level2 { chunk_size, .. } => Some(chunk_size),
            _ => None,
        }
    }
}

/// Level 2 batch size: the backend's own, or 1 for non-batching backends
/// (encodings are identical either way).
fn level2_batch<W: WalkBackend>(walk: &W) -> usize {
    walk.batch_size_hint().unwrap_or(1)
}

fn g_q(q: u64) -> RistrettoPoint {
    RistrettoPoint::mul_base(&Scalar::from(q))
}

fn merge_all<'s>(stats: Option<&mut WalkStats>, locals: impl Iterator<Item = &'s Option<WalkStats>>) {
    if let Some(s) = stats {
        for l in locals.flatten() {
            s.merge(l);
        }
    }
}

/// Run one walk per index of `starts` in parallel; results in index order.
/// Found pads are recorded in the per-task stats.
fn par_walks<P: PrfOracle, W: WalkBackend>(
    pool: &ThreadPool,
    starts: &[RistrettoPoint],
    step: RistrettoPoint,
    max_b: u64,
    prf: &P,
    walk: &W,
    collect_stats: bool,
) -> Vec<(Option<u64>, Option<WalkStats>)> {
    pool.install(|| {
        starts
            .par_iter()
            .map(|&start| {
                let mut local = collect_stats.then(WalkStats::default);
                let pad = walk.find_first_hit(prf, start, step, max_b, local.as_mut());
                if let (Some(pad), Some(s)) = (pad, local.as_mut()) {
                    s.record_pad(pad);
                }
                (pad, local)
            })
            .collect()
    })
}

/// `h_l + [mu] g` for all `(slot, mu)`, flattened at `slot * q + mu`.
fn flat_starts(hs: &[RistrettoPoint], mu_pts: &[RistrettoPoint]) -> Vec<RistrettoPoint> {
    hs.iter().flat_map(|h| mu_pts.iter().map(move |m| h + m)).collect()
}

// ---------------------------------------------------------------------------
// Enc / Eval
// ---------------------------------------------------------------------------

pub use crate::lhe::enc_batch;

/// `Eval` Phase 1 with the given mode (columns in parallel for Level1/2).
pub fn eval_lincomb_mode(
    ek: &EvalKey,
    functions: &[AffineFunction],
    cts: &[FreshCiphertext],
    exec: &ExecutionMode<'_>,
) -> EvalPoints {
    let Some(pool) = exec.pool() else {
        return lhe::eval_lincomb(ek, functions, cts);
    };
    let p = &ek.params;
    lhe::validate_eval_inputs(p, functions, cts);
    let cols: Vec<RistrettoPoint> = pool.install(|| {
        (0..=p.t)
            .into_par_iter()
            .map(|l| lhe::lincomb_column(functions, cts, l))
            .collect()
    });
    EvalPoints { h0: cols[0], h: cols[1..].to_vec() }
}

/// `Shrink` Sub-phase 2a (Event `E1`) with the given mode.
pub fn shrink_check_e1_mode<P: PrfOracle, W: WalkBackend>(
    ek: &EvalKey,
    pts: &EvalPoints,
    prf: &P,
    walk: &W,
    exec: &ExecutionMode<'_>,
    mut stats: Option<&mut WalkStats>,
) -> Result<(), AbortReason> {
    let g_neg = -RISTRETTO_BASEPOINT_POINT;
    let b = ek.params.b_steps();
    match *exec {
        ExecutionMode::None => lhe::shrink_check_e1(ek, pts, prf, walk, stats),
        // Long backward windows: chunk each slot's E1 walk across all workers.
        ExecutionMode::Level2 { pool, chunk_size } if b >= chunk_size => {
            let bs = level2_batch(walk);
            for h_l in &pts.h {
                if parallel_batched_find_first_hit(pool, prf, *h_l, g_neg, b, bs, chunk_size, stats.as_deref_mut())
                    .is_some()
                {
                    return Err(AbortReason::EventE1);
                }
            }
            Ok(())
        }
        ExecutionMode::Level1 { pool } | ExecutionMode::Level2 { pool, .. } => {
            let collect = stats.is_some();
            let res: Vec<(bool, Option<WalkStats>)> = pool.install(|| {
                pts.h
                    .par_iter()
                    .map(|h_l| {
                        let mut local = collect.then(WalkStats::default);
                        (walk.check_any_hit(prf, *h_l, g_neg, b, local.as_mut()), local)
                    })
                    .collect()
            });
            merge_all(stats, res.iter().map(|(_, s)| s));
            if res.iter().any(|(hit, _)| *hit) {
                Err(AbortReason::EventE1)
            } else {
                Ok(())
            }
        }
    }
}

/// `E2` / `E3` / rank for one slot's pads, in sequential `Shrink` order.
fn finish_slot(pads: &[Option<u64>]) -> Result<u64, AbortReason> {
    let pads: Vec<u64> = pads.iter().map(|p| p.ok_or(AbortReason::EventE2)).collect::<Result<_, _>>()?;
    lhe::check_e3(&pads)?;
    Ok(lhe::rank_of_zero(&pads))
}

/// `Shrink` Sub-phase 2b (forward walks, `E2` / `E3`, ranking) with the given mode.
pub fn shrink_walk_mode<P: PrfOracle, W: WalkBackend>(
    ek: &EvalKey,
    pts: &EvalPoints,
    prf: &P,
    walk: &W,
    exec: &ExecutionMode<'_>,
    mut stats: Option<&mut WalkStats>,
) -> Result<CompressedCiphertext, AbortReason> {
    let p = &ek.params;
    let q = p.q as usize;
    let max_b = p.lambda_t_steps();
    let mu_pts = lhe::mu_points(p.q);
    let step = g_q(p.q);
    let ranks = match *exec {
        ExecutionMode::None => return lhe::shrink_walk(ek, pts, prf, walk, stats),
        ExecutionMode::Level1 { pool } => {
            let starts = flat_starts(&pts.h, &mu_pts);
            let res = par_walks(pool, &starts, step, max_b, prf, walk, stats.is_some());
            merge_all(stats, res.iter().map(|(_, s)| s));
            let pads: Vec<Option<u64>> = res.iter().map(|(p, _)| *p).collect();
            pads.chunks(q).map(finish_slot).collect::<Result<Vec<_>, _>>()?
        }
        ExecutionMode::Level2 { pool, chunk_size } => {
            let bs = level2_batch(walk);
            let mut ranks = Vec::with_capacity(p.t);
            for h_l in &pts.h {
                let mut pads = Vec::with_capacity(q);
                for mu_g in &mu_pts {
                    let pad = parallel_batched_find_first_hit(
                        pool, prf, h_l + mu_g, step, max_b, bs, chunk_size, stats.as_deref_mut(),
                    )
                    .ok_or(AbortReason::EventE2)?;
                    if let Some(s) = stats.as_deref_mut() {
                        s.record_pad(pad);
                    }
                    pads.push(pad);
                }
                lhe::check_e3(&pads)?;
                ranks.push(lhe::rank_of_zero(&pads));
            }
            ranks
        }
    };
    Ok(CompressedCiphertext { h0: pts.h0.compress(), ranks })
}

/// Full `Shrink` with the given mode.
pub fn shrink_mode<P: PrfOracle, W: WalkBackend>(
    ek: &EvalKey,
    pts: &EvalPoints,
    prf: &P,
    walk: &W,
    exec: &ExecutionMode<'_>,
    mut stats: Option<&mut WalkStats>,
) -> Result<CompressedCiphertext, AbortReason> {
    shrink_check_e1_mode(ek, pts, prf, walk, exec, stats.as_deref_mut())?;
    shrink_walk_mode(ek, pts, prf, walk, exec, stats)
}

/// `LHE.Eval` (lincomb + `Shrink`) with the given mode.
pub fn eval_mode<P: PrfOracle, W: WalkBackend>(
    ek: &EvalKey,
    functions: &[AffineFunction],
    cts: &[FreshCiphertext],
    prf: &P,
    walk: &W,
    exec: &ExecutionMode<'_>,
    stats: Option<&mut WalkStats>,
) -> Result<CompressedCiphertext, AbortReason> {
    let pts = eval_lincomb_mode(ek, functions, cts, exec);
    shrink_mode(ek, &pts, prf, walk, exec, stats)
}

// ---------------------------------------------------------------------------
// Dec
// ---------------------------------------------------------------------------

/// `LHE.Dec` (`h'_l = [z_l] h_0`, then `Unshrink`) with the given mode.
pub fn decrypt_mode<P: PrfOracle, W: WalkBackend>(
    sk: &SecretKey,
    ct: &CompressedCiphertext,
    prf: &P,
    walk: &W,
    exec: &ExecutionMode<'_>,
    mut stats: Option<&mut WalkStats>,
) -> Result<Vec<u64>, DecError> {
    let Some(pool) = exec.pool() else {
        return lhe::decrypt_with_stats(sk, ct, prf, walk, stats);
    };
    let p = &sk.params;
    if ct.ranks.len() != p.t || sk.z.len() != p.t {
        return Err(DecError::WrongLength);
    }
    if ct.ranks.iter().any(|&u| u >= p.q) {
        return Err(DecError::InvalidRank);
    }
    let h0 = ct.h0.decompress().ok_or(DecError::InvalidPoint)?;
    let q = p.q as usize;
    let max_b = p.max_dec_steps_u64();
    let mu_pts = lhe::mu_points(p.q);
    let step = g_q(p.q);
    let h_prime: Vec<RistrettoPoint> = pool.install(|| sk.z.par_iter().map(|z| h0 * z).collect());
    match *exec {
        ExecutionMode::None => unreachable!("handled above"),
        ExecutionMode::Level1 { .. } => {
            let starts = flat_starts(&h_prime, &mu_pts);
            let res = par_walks(pool, &starts, step, max_b, prf, walk, stats.is_some());
            merge_all(stats, res.iter().map(|(_, s)| s));
            let pads: Vec<Option<u64>> = res.iter().map(|(p, _)| *p).collect();
            pads.chunks(q)
                .zip(&ct.ranks)
                .map(|(slot, &rank)| {
                    let slot: Vec<u64> =
                        slot.iter().map(|p| p.ok_or(DecError::ExceededMaxSteps)).collect::<Result<_, _>>()?;
                    lhe::select_by_rank(&slot, rank)
                })
                .collect()
        }
        ExecutionMode::Level2 { chunk_size, .. } => {
            let bs = level2_batch(walk);
            h_prime
                .iter()
                .zip(&ct.ranks)
                .map(|(hp, &rank)| {
                    let mut pads = Vec::with_capacity(q);
                    for mu_g in &mu_pts {
                        let pad = parallel_batched_find_first_hit(
                            pool, prf, hp + mu_g, step, max_b, bs, chunk_size, stats.as_deref_mut(),
                        )
                        .ok_or(DecError::ExceededMaxSteps)?;
                        if let Some(s) = stats.as_deref_mut() {
                            s.record_pad(pad);
                        }
                        pads.push(pad);
                    }
                    lhe::select_by_rank(&pads, rank)
                })
                .collect()
        }
    }
}
