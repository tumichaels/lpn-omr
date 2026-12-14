//! Swappable walk backends. Each backend lives in its own standalone file and
//! can be deleted without touching the other.

use curve25519_dalek::ristretto::RistrettoPoint;

use crate::prf::PrfOracle;

pub mod batched;
pub mod naive;
pub mod parallel_batched;

pub use batched::BatchedWalkBackend;
pub use naive::NaiveWalkBackend;

/// Optional walk counters. Pass `None` in the hot path for zero overhead.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WalkStats {
    /// Number of walks started.
    pub walks: u64,
    /// Number of PRF evaluations (points tested).
    pub prf_evals: u64,
    /// Sum of all recorded forward-walk pads (`Shrink` + `Unshrink`).
    pub pad_sum: u128,
    /// Number of recorded pads.
    pub pad_count: u64,
    /// Largest recorded pad.
    pub pad_max: u64,
}

impl WalkStats {
    pub fn record_pad(&mut self, pad: u64) {
        self.pad_sum += pad as u128;
        self.pad_count += 1;
        self.pad_max = self.pad_max.max(pad);
    }

    pub fn merge(&mut self, other: &WalkStats) {
        self.walks += other.walks;
        self.prf_evals += other.prf_evals;
        self.pad_sum += other.pad_sum;
        self.pad_count += other.pad_count;
        self.pad_max = self.pad_max.max(other.pad_max);
    }
}

/// A strategy for walking `start + b * step` for `b = 0, 1, ..., max_b` and
/// testing each encoding against a PRF.
pub trait WalkBackend: Send + Sync {
    /// Returns true if any b in 0..=max_b hits prf.is_zero(enc(start + b * step)).
    fn check_any_hit<P: PrfOracle>(
        &self,
        prf: &P,
        start: RistrettoPoint,
        step: RistrettoPoint,
        max_b: u64,
        stats: Option<&mut WalkStats>,
    ) -> bool;

    /// Returns the smallest b in 0..=max_b where prf.is_zero(enc(start + b * step)).
    fn find_first_hit<P: PrfOracle>(
        &self,
        prf: &P,
        start: RistrettoPoint,
        step: RistrettoPoint,
        max_b: u64,
        stats: Option<&mut WalkStats>,
    ) -> Option<u64>;

    /// Batch size for the chunked `Level2` walk
    /// ([`parallel_batched::parallel_batched_find_first_hit`]); `None` for
    /// backends that do not batch compressions.
    fn batch_size_hint(&self) -> Option<usize> {
        None
    }

    /// Short name for reports.
    fn name(&self) -> &'static str;
}
