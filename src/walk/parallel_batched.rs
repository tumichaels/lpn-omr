//! Level 2 intra-walk chunked parallelism (PLAN_MT.md Section 4).
//!
//! All `P` workers of a Rayon pool collaborate on **one** walk
//! `start + b * step`, `b in 0..=max_b`: the `b` range is cut into chunks of
//! `chunk_size` steps that workers claim from a shared atomic counter. Each
//! chunk is scanned with the halved-point trick of
//! [`super::BatchedWalkBackend`] (`double_and_compress_batch`), so every
//! encoding is bit-for-bit identical to the sequential backends.
//!
//! Correctness: no worker ever writes a value smaller than the true minimum
//! hit `b*` into `best_hit`, so the chunk containing `b*` always satisfies
//! `chunk_start <= b* < best_hit` until `b*` itself is recorded. Chunks are
//! claimed in increasing order, so the scan of that chunk is never skipped,
//! and the returned value is exactly the smallest hit, independent of
//! scheduling.
//!
//! This module is standalone: deleting it only removes `ExecutionMode::Level2`.

use std::sync::atomic::{AtomicU64, Ordering};

use curve25519_dalek::ristretto::RistrettoPoint;
use curve25519_dalek::scalar::Scalar;
use curve25519_dalek::traits::Identity;
use rayon::ThreadPool;

use super::WalkStats;
use crate::prf::PrfOracle;

/// Default number of walk steps per claimed chunk.
pub const DEFAULT_CHUNK_SIZE: u64 = 8192;

/// Smallest `b in 0..=max_b` with `prf.is_zero(enc(start + b * step))`,
/// searched cooperatively by every worker of `pool`.
///
/// Stats (if requested) count one walk and every PRF evaluation actually
/// performed — at least `b* + 1`, possibly more because of speculative
/// chunks past `b*`.
#[allow(clippy::too_many_arguments)]
pub fn parallel_batched_find_first_hit<P: PrfOracle>(
    pool: &ThreadPool,
    prf: &P,
    start: RistrettoPoint,
    step: RistrettoPoint,
    max_b: u64,
    batch_size: usize,
    chunk_size: u64,
    stats: Option<&mut WalkStats>,
) -> Option<u64> {
    assert!(batch_size >= 1, "batch_size must be >= 1");
    assert!(chunk_size >= 1, "chunk_size must be >= 1");

    // Halved space: [2] (start_half + b * half_step) == start + b * step.
    let inv2 = Scalar::from(2u64).invert();
    let start_half = start * inv2;
    let half_step = step * inv2;

    let next_chunk = AtomicU64::new(0);
    let best_hit = AtomicU64::new(u64::MAX);
    let buf_cap = (batch_size as u64).min(chunk_size).min(max_b.saturating_add(1)) as usize;

    let evals_per_worker: Vec<u64> = pool.broadcast(|_| {
        let mut buf = vec![RistrettoPoint::identity(); buf_cap];
        let mut evals: u64 = 0;
        loop {
            let k = next_chunk.fetch_add(1, Ordering::Relaxed);
            let Some(chunk_start) = k.checked_mul(chunk_size) else { break };
            if chunk_start > max_b || chunk_start >= best_hit.load(Ordering::Relaxed) {
                break;
            }
            let chunk_end = chunk_start.saturating_add(chunk_size - 1).min(max_b);
            // One scalar multiplication amortised over the whole chunk.
            let mut curr = start_half + Scalar::from(chunk_start) * half_step;
            let mut b = chunk_start;
            'chunk: loop {
                // Mid-chunk early exit: an earlier hit is already known.
                if b >= best_hit.load(Ordering::Relaxed) {
                    break;
                }
                // Mandatory clamping: never evaluate past chunk_end (<= max_b).
                let len = (chunk_end - b).saturating_add(1).min(buf_cap as u64) as usize;
                for slot in buf[..len].iter_mut() {
                    *slot = curr;
                    curr += half_step;
                }
                let encs = RistrettoPoint::double_and_compress_batch(&buf[..len]);
                for (idx, enc) in encs.iter().enumerate() {
                    evals += 1;
                    if prf.is_zero(enc.as_bytes()) {
                        best_hit.fetch_min(b + idx as u64, Ordering::Relaxed);
                        break 'chunk;
                    }
                }
                let last = b + (len as u64 - 1);
                if last >= chunk_end {
                    break;
                }
                b = last + 1;
            }
        }
        evals
    });

    if let Some(s) = stats {
        s.walks += 1;
        s.prf_evals += evals_per_worker.iter().sum::<u64>();
    }
    // `broadcast` joins every worker before returning, so this load observes
    // all `fetch_min` updates.
    let best = best_hit.load(Ordering::Acquire);
    (best != u64::MAX).then_some(best)
}
