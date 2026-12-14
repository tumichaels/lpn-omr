//! Naive walk: one full point compression (one field inverse square root) per step.

use curve25519_dalek::ristretto::RistrettoPoint;

use super::{WalkBackend, WalkStats};
use crate::prf::PrfOracle;

#[derive(Clone, Copy, Debug, Default)]
pub struct NaiveWalkBackend;

impl NaiveWalkBackend {
    pub fn new() -> Self {
        NaiveWalkBackend
    }
}

impl WalkBackend for NaiveWalkBackend {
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
        let mut curr = start;
        let mut result = None;
        let mut evals: u64 = 0;
        for b in 0..=max_b {
            evals += 1;
            let bytes = curr.compress().to_bytes();
            if prf.is_zero(&bytes) {
                result = Some(b);
                break;
            }
            if b < max_b {
                curr += step;
            }
        }
        if let Some(s) = stats {
            s.walks += 1;
            s.prf_evals += evals;
        }
        result
    }

    fn name(&self) -> &'static str {
        "naive"
    }
}
