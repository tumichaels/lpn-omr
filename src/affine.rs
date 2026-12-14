//! Affine functions over `Z_q` specified as manual coefficient arrays.

use rand::Rng;

/// Represents `f(x_0, ..., x_{tau-1}) = c0 + sum_{k=0..tau} coeffs[k] * x_k (mod q)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AffineFunction {
    pub c0: u64,
    /// Length `tau`, each entry in `0..q`.
    pub coeffs: Vec<u64>,
}

impl AffineFunction {
    /// Construct from `[c0, c1, ..., c_tau]`, asserting length == tau + 1 and all entries < q.
    pub fn from_slice(all_coeffs: &[u64], q: u64, tau: usize) -> Self {
        assert_eq!(
            all_coeffs.len(),
            tau + 1,
            "affine function needs tau + 1 = {} coefficients [c0, c1..c_tau], got {}",
            tau + 1,
            all_coeffs.len()
        );
        for (i, &c) in all_coeffs.iter().enumerate() {
            assert!(c < q, "coefficient c_{i} = {c} must be < q = {q}");
        }
        AffineFunction {
            c0: all_coeffs[0],
            coeffs: all_coeffs[1..].to_vec(),
        }
    }

    /// Specify all `t` functions from a 2D array:
    /// `&[&[c_{0,0}, c_{0,1}, ..., c_{0,tau}], ..., &[c_{t-1,0}, ...]]`
    pub fn batch_from_arrays(rows: &[&[u64]], q: u64, tau: usize, t: usize) -> Vec<Self> {
        assert_eq!(rows.len(), t, "need exactly t = {t} affine functions");
        rows.iter()
            .map(|r| AffineFunction::from_slice(r, q, tau))
            .collect()
    }

    /// Uniformly random function with all coefficients in `0..q`.
    pub fn random<R: Rng + ?Sized>(q: u64, tau: usize, rng: &mut R) -> Self {
        AffineFunction {
            c0: rng.gen_range(0..q),
            coeffs: (0..tau).map(|_| rng.gen_range(0..q)).collect(),
        }
    }

    /// Arity `tau`.
    pub fn tau(&self) -> usize {
        self.coeffs.len()
    }

    /// Plaintext evaluation mod q.
    pub fn eval_plain(&self, xs: &[u64], q: u64) -> u64 {
        (self.eval_lifted(xs) % q as u128) as u64
    }

    /// Lifted integer evaluation `c0 + sum_k coeffs[k] * xs[k]` over `Z` (no reduction).
    pub fn eval_lifted(&self, xs: &[u64]) -> u128 {
        assert_eq!(xs.len(), self.coeffs.len(), "input length must equal tau");
        self.coeffs
            .iter()
            .zip(xs)
            .fold(self.c0 as u128, |acc, (&c, &x)| acc + c as u128 * x as u128)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builders_and_eval() {
        let fs = AffineFunction::batch_from_arrays(&[&[1, 2, 0], &[2, 2, 2]], 3, 2, 2);
        assert_eq!(fs[0].c0, 1);
        assert_eq!(fs[0].coeffs, vec![2, 0]);
        assert_eq!(fs[1].eval_lifted(&[2, 2]), 2 + 4 + 4);
        assert_eq!(fs[1].eval_plain(&[2, 2], 3), 10 % 3);
    }

    #[test]
    #[should_panic]
    fn rejects_large_coeff() {
        AffineFunction::from_slice(&[0, 3], 3, 1);
    }

    #[test]
    #[should_panic]
    fn rejects_wrong_len() {
        AffineFunction::from_slice(&[0, 1, 2], 3, 1);
    }
}
