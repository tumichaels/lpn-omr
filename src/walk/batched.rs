//! Batched walk: amortises the field inverse square root of Ristretto
//! compression across `batch_size` points via
//! [`RistrettoPoint::double_and_compress_batch`].
//!
//! `double_and_compress_batch` returns `enc([2] P_i)`, so the walk runs over the
//! halved points `[2^-1](start + b * step)`. Because the group order is an odd
//! prime, `[2]([2^-1] X) = X` exactly, so every encoding (and hence every PRF
//! hit, pad and abort) is bit-for-bit identical to [`super::NaiveWalkBackend`].

use curve25519_dalek::ristretto::RistrettoPoint;
use curve25519_dalek::scalar::Scalar;
use curve25519_dalek::traits::Identity;

use super::{WalkBackend, WalkStats};
use crate::prf::PrfOracle;

pub const DEFAULT_BATCH_SIZE: usize = 128;

#[derive(Clone, Copy, Debug)]
pub struct BatchedWalkBackend {
    batch_size: usize,
    inv2: Scalar,
}

impl Default for BatchedWalkBackend {
    fn default() -> Self {
        Self::new(DEFAULT_BATCH_SIZE)
    }
}

impl BatchedWalkBackend {
    pub fn new(batch_size: usize) -> Self {
        assert!(batch_size >= 1, "batch_size must be >= 1");
        BatchedWalkBackend {
            batch_size,
            inv2: Scalar::from(2u64).invert(),
        }
    }

    pub fn batch_size(&self) -> usize {
        self.batch_size
    }
}

impl WalkBackend for BatchedWalkBackend {
    fn check_any_hit<P: PrfOracle>(
        &self,
        prf: &P,
        start: RistrettoPoint,
        step: RistrettoPoint,
        max_b: u64,
        stats: Option<&mut WalkStats>,
    ) -> bool {
        self.find_first_hit(prf, start, step, max_b, stats).is_some()
    }

    fn find_first_hit<P: PrfOracle>(
        &self,
        prf: &P,
        start: RistrettoPoint,
        step: RistrettoPoint,
        max_b: u64,
        stats: Option<&mut WalkStats>,
    ) -> Option<u64> {
        // Halved walk: [2] curr_b == start + b * step.
        let mut curr = start * self.inv2;
        let half_step = step * self.inv2;

        // One preallocated buffer per walk, never larger than needed.
        let cap = (self.batch_size as u64).min(max_b.saturating_add(1)) as usize;
        let mut buf = vec![RistrettoPoint::identity(); cap];

        let mut result = None;
        let mut evals: u64 = 0;
        let mut b: u64 = 0;
        'outer: loop {
            // Mandatory clamping: never evaluate b > max_b.
            let remaining = (max_b - b).saturating_add(1);
            let chunk_len = remaining.min(self.batch_size as u64) as usize;
            for slot in buf[..chunk_len].iter_mut() {
                *slot = curr;
                curr += half_step;
            }
            let encs = RistrettoPoint::double_and_compress_batch(&buf[..chunk_len]);
            for (i, enc) in encs.iter().enumerate() {
                evals += 1;
                if prf.is_zero(enc.as_bytes()) {
                    result = Some(b + i as u64);
                    break 'outer;
                }
            }
            let last = b + (chunk_len as u64 - 1);
            if last >= max_b {
                break;
            }
            b = last + 1;
        }
        if let Some(s) = stats {
            s.walks += 1;
            s.prf_evals += evals;
        }
        result
    }

    fn batch_size_hint(&self) -> Option<usize> {
        Some(self.batch_size)
    }

    fn name(&self) -> &'static str {
        "batched"
    }
}
