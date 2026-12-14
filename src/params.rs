//! Scheme parameters `(lambda, c, q, tau, t)` with the strict paper formulas
//!
//! ```text
//! B = q^2 * (tau + 1)
//! T = 6 * lambda^c * q^2 * t * (B + 1)
//! ```
//!
//! All derived quantities are computed with checked `u128` arithmetic. Because the
//! Ristretto255 group order `l ~ 2^252` is far above `2^128`, non-overflow of
//! `B + (q + 1) * lambda * T` in `u128` guarantees `l > B + (q + 1) * lambda * T`,
//! i.e. no wrap-around modulo the group order can occur.

use std::fmt;

/// Validated parameter set. Construct with [`Params::new`] or [`Params::preset`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Params {
    /// Security parameter `lambda` (also the walk-length multiplier `lambda * T`).
    pub lambda: u64,
    /// Exponent `c` in `lambda^c`.
    pub c: u32,
    /// Plaintext modulus `q`.
    pub q: u64,
    /// Number of input ciphertexts `tau` (arity of every affine function).
    pub tau: usize,
    /// Number of packed slots / affine functions `t`.
    pub t: usize,
    b_bound: u128,
    t_param: u128,
    lambda_t: u128,
    max_dec_steps: u128,
    b_u64: u64,
    lambda_t_u64: u64,
    max_dec_steps_u64: u64,
}

/// Error returned when a parameter set is invalid or its derived values overflow.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ParamError {
    Invalid(String),
    Overflow(String),
}

impl fmt::Display for ParamError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ParamError::Invalid(s) => write!(f, "invalid parameters: {s}"),
            ParamError::Overflow(s) => write!(f, "parameter overflow: {s}"),
        }
    }
}

impl std::error::Error for ParamError {}

/// Names accepted by [`Params::preset`] (`all` is handled by the CLI).
pub const PRESET_NAMES: [&str; 4] = ["smoke", "small", "medium", "large"];

impl Params {
    /// Validate `(lambda, c, q, tau, t)` and compute `B`, `T`, `lambda*T` and
    /// `max_dec_steps = lambda*T + B/q + 2` with checked `u128` arithmetic.
    pub fn new(lambda: u64, c: u32, q: u64, tau: usize, t: usize) -> Result<Self, ParamError> {
        if lambda < 1 {
            return Err(ParamError::Invalid("lambda must be >= 1".into()));
        }
        if c < 1 {
            return Err(ParamError::Invalid("c must be >= 1".into()));
        }
        if q < 2 {
            return Err(ParamError::Invalid("q must be >= 2".into()));
        }
        if tau < 1 {
            return Err(ParamError::Invalid("tau must be >= 1".into()));
        }
        if t < 1 {
            return Err(ParamError::Invalid("t must be >= 1".into()));
        }

        let ov = |what: &str| ParamError::Overflow(format!("{what} overflows u128"));
        let q128 = q as u128;
        let q2 = q128.checked_mul(q128).ok_or_else(|| ov("q^2"))?;
        let tau_p1 = (tau as u128).checked_add(1).ok_or_else(|| ov("tau + 1"))?;
        let b_bound = q2.checked_mul(tau_p1).ok_or_else(|| ov("B = q^2 (tau + 1)"))?;
        let lam_c = (lambda as u128)
            .checked_pow(c)
            .ok_or_else(|| ov("lambda^c"))?;
        let b_p1 = b_bound.checked_add(1).ok_or_else(|| ov("B + 1"))?;
        let t_param = 6u128
            .checked_mul(lam_c)
            .and_then(|x| x.checked_mul(q2))
            .and_then(|x| x.checked_mul(t as u128))
            .and_then(|x| x.checked_mul(b_p1))
            .ok_or_else(|| ov("T = 6 lambda^c q^2 t (B + 1)"))?;
        let lambda_t = (lambda as u128)
            .checked_mul(t_param)
            .ok_or_else(|| ov("lambda * T"))?;
        // Group-order condition l > B + (q + 1) * lambda * T (implied by fitting in u128).
        (q128 + 1)
            .checked_mul(lambda_t)
            .and_then(|x| x.checked_add(b_bound))
            .ok_or_else(|| ov("B + (q + 1) * lambda * T"))?;
        let max_dec_steps = lambda_t
            .checked_add(b_bound / q128)
            .and_then(|x| x.checked_add(2))
            .ok_or_else(|| ov("max_dec_steps = lambda*T + B/q + 2"))?;

        let to_u64 = |v: u128, what: &str| {
            u64::try_from(v).map_err(|_| {
                ParamError::Overflow(format!(
                    "{what} = {v} exceeds u64::MAX; walk step limits must fit in u64"
                ))
            })
        };
        let b_u64 = to_u64(b_bound, "B")?;
        let lambda_t_u64 = to_u64(lambda_t, "lambda * T")?;
        let max_dec_steps_u64 = to_u64(max_dec_steps, "max_dec_steps")?;

        Ok(Params {
            lambda,
            c,
            q,
            tau,
            t,
            b_bound,
            t_param,
            lambda_t,
            max_dec_steps,
            b_u64,
            lambda_t_u64,
            max_dec_steps_u64,
        })
    }

    /// Named presets from PLAN.md Section 5.
    pub fn preset(name: &str) -> Option<Self> {
        let p = match name {
            "smoke" => Params::new(8, 1, 3, 2, 2),
            "small" => Params::new(128, 1, 3, 2, 2),
            "medium" => Params::new(128, 1, 3, 5, 4),
            "large" => Params::new(128, 1, 5, 10, 10),
            _ => return None,
        };
        Some(p.expect("presets are valid"))
    }

    /// `B = q^2 (tau + 1)`.
    pub fn b_bound(&self) -> u128 {
        self.b_bound
    }
    /// `T = 6 lambda^c q^2 t (B + 1)`.
    pub fn t_param(&self) -> u128 {
        self.t_param
    }
    /// `lambda * T`, the forward-walk bound used by `Shrink`.
    pub fn lambda_t(&self) -> u128 {
        self.lambda_t
    }
    /// `lambda * T + B / q + 2`, the forward-walk bound used by `Unshrink`.
    pub fn max_dec_steps(&self) -> u128 {
        self.max_dec_steps
    }
    /// `B` as a walk step limit.
    pub fn b_steps(&self) -> u64 {
        self.b_u64
    }
    /// `lambda * T` as a walk step limit.
    pub fn lambda_t_steps(&self) -> u64 {
        self.lambda_t_u64
    }
    /// `max_dec_steps` as a walk step limit.
    pub fn max_dec_steps_u64(&self) -> u64 {
        self.max_dec_steps_u64
    }

    /// Expected total PRF walk steps for one Eval + Dec: `2 * t * q * T`.
    pub fn expected_walk_steps(&self) -> u128 {
        2u128
            .saturating_mul(self.t as u128)
            .saturating_mul(self.q as u128)
            .saturating_mul(self.t_param)
    }

    /// Fixed width used to bit-pack one rank in `0..q`.
    pub fn bits_per_rank(&self) -> usize {
        bits_per_rank(self.q)
    }

    /// Compact human-readable label, e.g. `l=8 c=1 q=3 tau=2 t=2`.
    pub fn label(&self) -> String {
        format!(
            "l={} c={} q={} tau={} t={}",
            self.lambda, self.c, self.q, self.tau, self.t
        )
    }
}

/// `bits_per_rank = u64::BITS - (q - 1).leading_zeros()`.
pub fn bits_per_rank(q: u64) -> usize {
    assert!(q >= 2, "q must be >= 2");
    (u64::BITS - (q - 1).leading_zeros()) as usize
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preset_values_match_plan() {
        let s = Params::preset("smoke").unwrap();
        assert_eq!((s.b_bound(), s.t_param()), (27, 24_192));
        let s = Params::preset("small").unwrap();
        assert_eq!((s.b_bound(), s.t_param()), (27, 387_072));
        let s = Params::preset("medium").unwrap();
        assert_eq!((s.b_bound(), s.t_param()), (54, 1_520_640));
        let s = Params::preset("large").unwrap();
        assert_eq!((s.b_bound(), s.t_param()), (275, 52_992_000));
        let s = Params::new(4, 1, 3, 1, 1).unwrap();
        assert_eq!((s.b_bound(), s.t_param()), (18, 4104));
        assert_eq!(s.max_dec_steps(), 4 * 4104 + 6 + 2);
    }

    #[test]
    fn rejects_invalid_and_overflow() {
        assert!(Params::new(0, 1, 3, 1, 1).is_err());
        assert!(Params::new(1, 0, 3, 1, 1).is_err());
        assert!(Params::new(1, 1, 1, 1, 1).is_err());
        assert!(Params::new(1, 1, 3, 0, 1).is_err());
        assert!(Params::new(1, 1, 3, 1, 0).is_err());
        assert!(matches!(
            Params::new(u64::MAX, 4, 3, 1, 1),
            Err(ParamError::Overflow(_))
        ));
        // Fits in u128 but lambda*T exceeds u64.
        assert!(matches!(
            Params::new(1 << 20, 2, 1 << 10, 1, 1),
            Err(ParamError::Overflow(_))
        ));
    }

    #[test]
    fn bits_per_rank_values() {
        assert_eq!(bits_per_rank(2), 1);
        assert_eq!(bits_per_rank(3), 2);
        assert_eq!(bits_per_rank(4), 2);
        assert_eq!(bits_per_rank(5), 3);
        assert_eq!(bits_per_rank(16), 4);
        assert_eq!(bits_per_rank(257), 9);
    }
}
