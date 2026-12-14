//! Pluggable PRF oracle used by `Shrink` / `Unshrink`.

/// A PRF zero-test on compressed Ristretto encodings.
///
/// Static dispatch only (generic parameter), so the hot walk loops pay no
/// virtual-call cost. Implementations must be stateless (`&self`) and `Sync`
/// so walks can later be parallelised.
pub trait PrfOracle: Sync {
    /// Returns `true` iff `PRF(seed, point_bytes) == 0`.
    fn is_zero(&self, point_bytes: &[u8; 32]) -> bool;
}

/// Keyed-BLAKE3 PRF with an exact `1/T` zero probability.
///
/// Hashes the 32-byte compressed point under the 32-byte key, reads bytes
/// `0..16` as a little-endian `u128`, and reports a zero hit iff
/// `val % T == 0`. `T` is **not** rounded to a power of two (modulo bias
/// `< 2^-64` for every `T < 2^64`).
#[derive(Clone)]
pub struct Blake3Prf {
    seed: [u8; 32],
    t_param: u128,
}

impl Blake3Prf {
    pub fn new(seed: [u8; 32], t_param: u128) -> Self {
        assert!(t_param >= 1, "PRF modulus T must be >= 1");
        Blake3Prf { seed, t_param }
    }

    pub fn t_param(&self) -> u128 {
        self.t_param
    }

    /// The raw PRF output `val mod T` (useful for diagnostics/tests).
    pub fn eval(&self, point_bytes: &[u8; 32]) -> u128 {
        let h = blake3::keyed_hash(&self.seed, point_bytes);
        let bytes: [u8; 16] = h.as_bytes()[..16].try_into().expect("16 bytes");
        u128::from_le_bytes(bytes) % self.t_param
    }
}

impl std::fmt::Debug for Blake3Prf {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Blake3Prf")
            .field("t_param", &self.t_param)
            .finish_non_exhaustive()
    }
}

impl PrfOracle for Blake3Prf {
    #[inline]
    fn is_zero(&self, point_bytes: &[u8; 32]) -> bool {
        self.eval(point_bytes) == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_rate_is_about_one_over_t() {
        let prf = Blake3Prf::new([7u8; 32], 50);
        let mut hits = 0u32;
        let n = 200_000u32;
        for i in 0..n {
            let mut b = [0u8; 32];
            b[..4].copy_from_slice(&i.to_le_bytes());
            if prf.is_zero(&b) {
                hits += 1;
            }
        }
        // Expected 4000; allow generous slack.
        assert!((3500..4500).contains(&hits), "hits = {hits}");
    }
}
