//! Packed ElGamal LHE over `Z_q` with ciphertext compression (Construction C.3).
//!
//! Indexing is 0-based: slot / row `j in 0..t`, column `l in 0..=t`, where
//! column 0 is the preamble `g^r` and column `l >= 1` belongs to slot `l - 1`.

use std::fmt;
use std::ops::Index;

use curve25519_dalek::constants::RISTRETTO_BASEPOINT_POINT;
use curve25519_dalek::ristretto::{CompressedRistretto, RistrettoPoint};
use curve25519_dalek::scalar::Scalar;
use curve25519_dalek::traits::{Identity, VartimeMultiscalarMul};
use rand::{CryptoRng, RngCore, SeedableRng};
use rand_chacha::ChaCha20Rng;
use rayon::prelude::*;

use crate::affine::AffineFunction;
use crate::parallel::ExecutionMode;
use crate::params::{Params, bits_per_rank};
use crate::prf::Blake3Prf;
use crate::prf::PrfOracle;
use crate::walk::{WalkBackend, WalkStats};

// ---------------------------------------------------------------------------
// Keys and ciphertexts
// ---------------------------------------------------------------------------

/// Decryption key: PRF seed plus `t` ElGamal secret exponents `z_0..z_{t-1}`.
#[derive(Clone, Debug)]
pub struct SecretKey {
    pub seed: [u8; 32],
    pub z: Vec<Scalar>,
    pub params: Params,
}

/// Evaluation key: PRF seed plus the public bounds `B`, `T` (derived from
/// `params`; `g` is the fixed Ristretto basepoint).
#[derive(Clone, Debug)]
pub struct EvalKey {
    pub seed: [u8; 32],
    pub b_bound: u128,
    pub t_param: u128,
    pub params: Params,
}

impl SecretKey {
    /// Keyed-BLAKE3 PRF used by `Unshrink`.
    pub fn prf(&self) -> Blake3Prf {
        Blake3Prf::new(self.seed, self.params.t_param())
    }

    /// The evaluation key that belongs with this secret key.
    pub fn eval_key(&self) -> EvalKey {
        EvalKey {
            seed: self.seed,
            b_bound: self.params.b_bound(),
            t_param: self.params.t_param(),
            params: self.params,
        }
    }

    /// Canonical wire encoding: 32-byte seed followed by `t` 32-byte scalars.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(32 + 32 * self.z.len());
        out.extend_from_slice(&self.seed);
        for z in &self.z {
            out.extend_from_slice(z.as_bytes());
        }
        out
    }
}

impl EvalKey {
    /// Keyed-BLAKE3 PRF used by `Shrink`.
    pub fn prf(&self) -> Blake3Prf {
        Blake3Prf::new(self.seed, self.t_param)
    }

    /// Canonical wire encoding: only the 32-byte seed (`g` is fixed, `B` and
    /// `T` are derived from `Params`).
    pub fn to_bytes(&self) -> [u8; 32] {
        self.seed
    }
}

/// A fresh `t x (t + 1)` ciphertext matrix, stored row-major; `ct[j][l]` is
/// row `j`, column `l`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FreshCiphertext {
    t: usize,
    points: Vec<RistrettoPoint>,
}

impl FreshCiphertext {
    pub fn t(&self) -> usize {
        self.t
    }

    pub fn get(&self, row: usize, col: usize) -> &RistrettoPoint {
        assert!(row < self.t && col <= self.t, "ciphertext index out of range");
        &self.points[row * (self.t + 1) + col]
    }

    /// Theoretical size: `32 * t * (t + 1)` bytes (compressed points).
    pub fn theoretical_bytes(&self) -> usize {
        32 * self.points.len()
    }

    /// In-memory size of the point matrix.
    pub fn in_memory_bytes(&self) -> usize {
        std::mem::size_of::<RistrettoPoint>() * self.points.len()
    }
}

impl Index<usize> for FreshCiphertext {
    type Output = [RistrettoPoint];
    fn index(&self, row: usize) -> &[RistrettoPoint] {
        let w = self.t + 1;
        &self.points[row * w..(row + 1) * w]
    }
}

/// Compressed ciphertext: `h_0` plus `t` ranks `u_l in Z_q`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompressedCiphertext {
    pub h0: CompressedRistretto,
    pub ranks: Vec<u64>,
}

/// Serialization error for [`CompressedCiphertext::from_bytes`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SerError {
    WrongLength { expected: usize, got: usize },
    RankOutOfRange { slot: usize, rank: u64 },
    NonZeroPadding,
}

impl fmt::Display for SerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SerError::WrongLength { expected, got } => {
                write!(f, "wrong length: expected {expected} bytes, got {got}")
            }
            SerError::RankOutOfRange { slot, rank } => {
                write!(f, "rank {rank} in slot {slot} is out of range")
            }
            SerError::NonZeroPadding => write!(f, "non-zero padding bits"),
        }
    }
}

impl std::error::Error for SerError {}

impl CompressedCiphertext {
    /// Serialized length: `32 + ceil(t * bits_per_rank / 8)`.
    pub fn serialized_len(q: u64, t: usize) -> usize {
        32 + (t * bits_per_rank(q)).div_ceil(8)
    }

    /// 32-byte `h0` followed by the ranks packed LSB-first at
    /// `bits_per_rank(q)` bits each, zero-padding the final byte.
    pub fn to_bytes(&self, q: u64) -> Vec<u8> {
        let bpr = bits_per_rank(q);
        let t = self.ranks.len();
        let mut out = vec![0u8; Self::serialized_len(q, t)];
        out[..32].copy_from_slice(self.h0.as_bytes());
        let body = &mut out[32..];
        for (i, &rank) in self.ranks.iter().enumerate() {
            assert!(rank < q, "rank {rank} must be < q");
            for bit in 0..bpr {
                if (rank >> bit) & 1 == 1 {
                    let idx = i * bpr + bit;
                    body[idx / 8] |= 1 << (idx % 8);
                }
            }
        }
        out
    }

    /// Inverse of [`Self::to_bytes`]; rejects wrong lengths, ranks `>= q`
    /// and non-zero padding bits.
    pub fn from_bytes(bytes: &[u8], q: u64, t: usize) -> Result<Self, SerError> {
        let expected = Self::serialized_len(q, t);
        if bytes.len() != expected {
            return Err(SerError::WrongLength {
                expected,
                got: bytes.len(),
            });
        }
        let bpr = bits_per_rank(q);
        let mut h0 = [0u8; 32];
        h0.copy_from_slice(&bytes[..32]);
        let body = &bytes[32..];
        let bit = |idx: usize| (body[idx / 8] >> (idx % 8)) & 1;
        let mut ranks = Vec::with_capacity(t);
        for slot in 0..t {
            let mut rank = 0u64;
            for b in 0..bpr {
                rank |= (bit(slot * bpr + b) as u64) << b;
            }
            if rank >= q {
                return Err(SerError::RankOutOfRange { slot, rank });
            }
            ranks.push(rank);
        }
        if (t * bpr..body.len() * 8).any(|idx| bit(idx) != 0) {
            return Err(SerError::NonZeroPadding);
        }
        Ok(CompressedCiphertext {
            h0: CompressedRistretto(h0),
            ranks,
        })
    }
}

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

/// `Eval` output `bot`: which bad event caused the abort.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AbortReason {
    /// A PRF zero lies in the backward window `h_l - b g`, `b in 0..=B`.
    EventE1,
    /// Some forward walk found no PRF zero within `0..=lambda T` steps.
    EventE2,
    /// Two residues' pads are within distance 1 of each other.
    EventE3,
}

impl fmt::Display for AbortReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self {
            AbortReason::EventE1 => "E1",
            AbortReason::EventE2 => "E2",
            AbortReason::EventE3 => "E3",
        };
        f.write_str(s)
    }
}

impl std::error::Error for AbortReason {}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecError {
    /// `h0` does not decode to a Ristretto point.
    InvalidPoint,
    /// A decryption walk found no PRF zero within `max_dec_steps`.
    ExceededMaxSteps,
    /// A rank is `>= q`.
    InvalidRank,
    /// Number of ranks differs from `t`.
    WrongLength,
}

impl fmt::Display for DecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self, f)
    }
}

impl std::error::Error for DecError {}

// ---------------------------------------------------------------------------
// Gen / Enc
// ---------------------------------------------------------------------------

/// `LHE.Gen`: sample a 32-byte PRF seed and `t` uniform exponents.
pub fn keygen<R: RngCore + CryptoRng>(params: &Params, rng: &mut R) -> (SecretKey, EvalKey) {
    let mut seed = [0u8; 32];
    rng.fill_bytes(&mut seed);
    let z = (0..params.t).map(|_| Scalar::random(rng)).collect();
    let sk = SecretKey {
        seed,
        z,
        params: *params,
    };
    let ek = sk.eval_key();
    (sk, ek)
}

/// `LHE.Enc`: encrypt `mu in Z_q^t` with fresh row randomizers.
pub fn encrypt<R: RngCore + CryptoRng>(sk: &SecretKey, mu: &[u64], rng: &mut R) -> FreshCiphertext {
    let r: Vec<Scalar> = (0..sk.params.t).map(|_| Scalar::random(rng)).collect();
    enc_with_randomness(sk, mu, &r)
}

/// Deterministic per-ciphertext RNG seed: `BLAKE3_keyed(master_seed, k_le64)`.
pub fn enc_batch_seed(master_seed: &[u8; 32], k: usize) -> [u8; 32] {
    *blake3::keyed_hash(master_seed, &(k as u64).to_le_bytes()).as_bytes()
}

/// Batch `LHE.Enc` of `tau` inputs. Ciphertext `k` uses its own
/// `ChaCha20Rng` seeded by [`enc_batch_seed`]`(master_seed, k)`, so every
/// [`ExecutionMode`] produces byte-for-byte identical ciphertexts.
pub fn enc_batch(
    sk: &SecretKey,
    inputs: &[Vec<u64>],
    master_seed: [u8; 32],
    exec: &ExecutionMode<'_>,
) -> Vec<FreshCiphertext> {
    let enc_k = |k: usize| {
        let mut ct_rng = ChaCha20Rng::from_seed(enc_batch_seed(&master_seed, k));
        encrypt(sk, &inputs[k], &mut ct_rng)
    };
    match exec.pool() {
        None => (0..inputs.len()).map(enc_k).collect(),
        Some(pool) => pool.install(|| (0..inputs.len()).into_par_iter().map(enc_k).collect()),
    }
}

/// `LHE.Enc` with explicit randomizers `r_0..r_{t-1}` (white-box test hook).
///
/// * column 0: `[r_j] g`
/// * column `l >= 1`: `[r_j z_{l-1} + mu_j * 1{l == j+1}] g`
pub fn enc_with_randomness(sk: &SecretKey, mu: &[u64], r: &[Scalar]) -> FreshCiphertext {
    let p = &sk.params;
    let t = p.t;
    assert_eq!(mu.len(), t, "plaintext must have t = {t} slots");
    assert_eq!(r.len(), t, "need t = {t} randomizers");
    assert_eq!(sk.z.len(), t, "secret key must have t exponents");
    for (j, &m) in mu.iter().enumerate() {
        assert!(m < p.q, "mu[{j}] = {m} must be < q = {}", p.q);
    }
    let mut points = Vec::with_capacity(t * (t + 1));
    for j in 0..t {
        points.push(RistrettoPoint::mul_base(&r[j]));
        for l in 1..=t {
            let mut e = r[j] * sk.z[l - 1];
            if l == j + 1 {
                e += Scalar::from(mu[j]);
            }
            points.push(RistrettoPoint::mul_base(&e));
        }
    }
    FreshCiphertext { t, points }
}

// ---------------------------------------------------------------------------
// Eval
// ---------------------------------------------------------------------------

/// Output of `Eval` Phase 1: `h_0` and `h[l-1] = h_l` for `l in 1..=t`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EvalPoints {
    pub h0: RistrettoPoint,
    pub h: Vec<RistrettoPoint>,
}

pub(crate) fn validate_eval_inputs(p: &Params, functions: &[AffineFunction], cts: &[FreshCiphertext]) {
    assert_eq!(functions.len(), p.t, "need exactly t = {} functions", p.t);
    assert_eq!(cts.len(), p.tau, "need exactly tau = {} ciphertexts", p.tau);
    for (j, f) in functions.iter().enumerate() {
        assert_eq!(f.coeffs.len(), p.tau, "function {j} must have tau coefficients");
        assert!(f.c0 < p.q, "function {j}: c0 must be < q");
        assert!(
            f.coeffs.iter().all(|&c| c < p.q),
            "function {j}: coefficients must be < q"
        );
    }
    for (k, ct) in cts.iter().enumerate() {
        assert_eq!(ct.t, p.t, "ciphertext {k} has wrong slot count");
    }
}

/// Column `l` of `Eval` Phase 1: `h_l = MSM_{k,j}(c_{j,k}, ct_k[j][l])`, plus
/// `[c_{l-1,0}] g` for `l >= 1`. Inputs must already be validated.
pub(crate) fn lincomb_column(functions: &[AffineFunction], cts: &[FreshCiphertext], l: usize) -> RistrettoPoint {
    let n = cts.len() * functions.len();
    let mut scalars = Vec::with_capacity(n);
    let mut points = Vec::with_capacity(n);
    for (k, ct) in cts.iter().enumerate() {
        for (j, f) in functions.iter().enumerate() {
            let c = f.coeffs[k];
            if c != 0 {
                scalars.push(Scalar::from(c));
                points.push(ct[j][l]);
            }
        }
    }
    let mut h = if scalars.is_empty() {
        RistrettoPoint::identity()
    } else {
        RistrettoPoint::vartime_multiscalar_mul(&scalars, &points)
    };
    if l >= 1 {
        let c0 = functions[l - 1].c0;
        if c0 != 0 {
            h += RistrettoPoint::mul_base(&Scalar::from(c0));
        }
    }
    h
}

/// `Eval` Phase 1 — homomorphic linear combination.
///
/// `h_l = sum_{k, j} c_{j,k} * ct_k[j][l]` (MSM per column), then
/// `h_l += [c_{l-1,0}] g` for `l >= 1`.
pub fn eval_lincomb(ek: &EvalKey, functions: &[AffineFunction], cts: &[FreshCiphertext]) -> EvalPoints {
    let p = &ek.params;
    validate_eval_inputs(p, functions, cts);
    let t = p.t;
    // Column loop: independent outputs (parallelised in `crate::parallel`).
    let cols: Vec<RistrettoPoint> = (0..=t).map(|l| lincomb_column(functions, cts, l)).collect();
    EvalPoints {
        h0: cols[0],
        h: cols[1..].to_vec(),
    }
}

/// `[mu] g` for `mu in 0..q`.
pub(crate) fn mu_points(q: u64) -> Vec<RistrettoPoint> {
    let g = RISTRETTO_BASEPOINT_POINT;
    let mut out = Vec::with_capacity(q as usize);
    let mut acc = RistrettoPoint::identity();
    for _ in 0..q {
        out.push(acc);
        acc += g;
    }
    out
}

/// `Shrink` Sub-phase 2a — Event `E1` for every slot: abort if
/// `PRF(h_l + b * (-g)) == 0` for any `b in 0..=B`.
pub fn shrink_check_e1<P: PrfOracle, W: WalkBackend>(
    ek: &EvalKey,
    pts: &EvalPoints,
    prf: &P,
    walk: &W,
    mut stats: Option<&mut WalkStats>,
) -> Result<(), AbortReason> {
    let g_neg = -RISTRETTO_BASEPOINT_POINT;
    let b = ek.params.b_steps();
    for h_l in &pts.h {
        if walk.check_any_hit(prf, *h_l, g_neg, b, stats.as_deref_mut()) {
            return Err(AbortReason::EventE1);
        }
    }
    Ok(())
}

/// Raw `Shrink` pads for one slot (white-box hook): for each `mu in 0..q`
/// the smallest `pad_mu in 0..=lambda T` with
/// `PRF(h_l + [mu] g + pad_mu [q] g) == 0`, or `EventE2`.
pub fn shrink_slot_pads<P: PrfOracle, W: WalkBackend>(
    ek: &EvalKey,
    h_l: &RistrettoPoint,
    prf: &P,
    walk: &W,
    stats: Option<&mut WalkStats>,
) -> Result<Vec<u64>, AbortReason> {
    let p = &ek.params;
    let mu_pts = mu_points(p.q);
    let g_q = RistrettoPoint::mul_base(&Scalar::from(p.q));
    slot_pads_inner(p, h_l, &mu_pts, &g_q, prf, walk, stats)
}

fn slot_pads_inner<P: PrfOracle, W: WalkBackend>(
    p: &Params,
    h_l: &RistrettoPoint,
    mu_pts: &[RistrettoPoint],
    g_q: &RistrettoPoint,
    prf: &P,
    walk: &W,
    mut stats: Option<&mut WalkStats>,
) -> Result<Vec<u64>, AbortReason> {
    let max_b = p.lambda_t_steps();
    let mut pads = Vec::with_capacity(mu_pts.len());
    // mu loop: independent walks (Rayon seam).
    for mu_g in mu_pts {
        let start = h_l + mu_g;
        match walk.find_first_hit(prf, start, *g_q, max_b, stats.as_deref_mut()) {
            Some(pad) => {
                if let Some(s) = stats.as_deref_mut() {
                    s.record_pad(pad);
                }
                pads.push(pad)
            }
            None => return Err(AbortReason::EventE2),
        }
    }
    Ok(pads)
}

/// Event `E3`: abort if `|pad_mu - pad_mu'| <= 1` for any `mu < mu'`.
pub fn check_e3(pads: &[u64]) -> Result<(), AbortReason> {
    for (i, &a) in pads.iter().enumerate() {
        for &b in &pads[i + 1..] {
            if a.abs_diff(b) <= 1 {
                return Err(AbortReason::EventE3);
            }
        }
    }
    Ok(())
}

/// `u = |{mu : pad_mu < pad_0}|`.
pub fn rank_of_zero(pads: &[u64]) -> u64 {
    pads.iter().filter(|&&p| p < pads[0]).count() as u64
}

/// `Shrink` Sub-phase 2b — forward walks, `E2`/`E3` checks and ranking.
/// Assumes [`shrink_check_e1`] already passed.
pub fn shrink_walk<P: PrfOracle, W: WalkBackend>(
    ek: &EvalKey,
    pts: &EvalPoints,
    prf: &P,
    walk: &W,
    mut stats: Option<&mut WalkStats>,
) -> Result<CompressedCiphertext, AbortReason> {
    let p = &ek.params;
    let mu_pts = mu_points(p.q);
    let g_q = RistrettoPoint::mul_base(&Scalar::from(p.q));
    let mut ranks = Vec::with_capacity(p.t);
    // Slot loop: independent outputs (Rayon seam).
    for h_l in &pts.h {
        let pads = slot_pads_inner(p, h_l, &mu_pts, &g_q, prf, walk, stats.as_deref_mut())?;
        check_e3(&pads)?;
        ranks.push(rank_of_zero(&pads));
    }
    Ok(CompressedCiphertext {
        h0: pts.h0.compress(),
        ranks,
    })
}

/// Full `Shrink`: `E1` check over all slots, then forward walks.
pub fn shrink<P: PrfOracle, W: WalkBackend>(
    ek: &EvalKey,
    pts: &EvalPoints,
    prf: &P,
    walk: &W,
    mut stats: Option<&mut WalkStats>,
) -> Result<CompressedCiphertext, AbortReason> {
    shrink_check_e1(ek, pts, prf, walk, stats.as_deref_mut())?;
    shrink_walk(ek, pts, prf, walk, stats)
}

/// `LHE.Eval`: linear combination followed by `Shrink`.
pub fn eval<P: PrfOracle, W: WalkBackend>(
    ek: &EvalKey,
    functions: &[AffineFunction],
    cts: &[FreshCiphertext],
    prf: &P,
    walk: &W,
) -> Result<CompressedCiphertext, AbortReason> {
    eval_with_stats(ek, functions, cts, prf, walk, None)
}

/// [`eval`] with optional walk statistics.
pub fn eval_with_stats<P: PrfOracle, W: WalkBackend>(
    ek: &EvalKey,
    functions: &[AffineFunction],
    cts: &[FreshCiphertext],
    prf: &P,
    walk: &W,
    stats: Option<&mut WalkStats>,
) -> Result<CompressedCiphertext, AbortReason> {
    let pts = eval_lincomb(ek, functions, cts);
    shrink(ek, &pts, prf, walk, stats)
}

// ---------------------------------------------------------------------------
// Dec
// ---------------------------------------------------------------------------

/// Raw `Unshrink` pads (white-box hook): for each `mu in 0..q` the smallest
/// `pad'_mu in 0..=max_dec_steps` with `PRF(h' + [mu] g + pad'_mu [q] g) == 0`.
pub fn unshrink_pads<P: PrfOracle, W: WalkBackend>(
    params: &Params,
    h_prime: &RistrettoPoint,
    prf: &P,
    walk: &W,
    stats: Option<&mut WalkStats>,
) -> Result<Vec<u64>, DecError> {
    let mu_pts = mu_points(params.q);
    let g_q = RistrettoPoint::mul_base(&Scalar::from(params.q));
    unshrink_pads_inner(params, h_prime, &mu_pts, &g_q, prf, walk, stats)
}

fn unshrink_pads_inner<P: PrfOracle, W: WalkBackend>(
    params: &Params,
    h_prime: &RistrettoPoint,
    mu_pts: &[RistrettoPoint],
    g_q: &RistrettoPoint,
    prf: &P,
    walk: &W,
    mut stats: Option<&mut WalkStats>,
) -> Result<Vec<u64>, DecError> {
    let max_b = params.max_dec_steps_u64();
    let mut pads = Vec::with_capacity(mu_pts.len());
    for mu_g in mu_pts {
        let start = h_prime + mu_g;
        match walk.find_first_hit(prf, start, *g_q, max_b, stats.as_deref_mut()) {
            Some(pad) => {
                if let Some(s) = stats.as_deref_mut() {
                    s.record_pad(pad);
                }
                pads.push(pad)
            }
            None => return Err(DecError::ExceededMaxSteps),
        }
    }
    Ok(pads)
}

/// Select the `mu` at 0-based index `rank` after sorting `(pad'_mu, mu)` ascending.
pub fn select_by_rank(pads: &[u64], rank: u64) -> Result<u64, DecError> {
    if rank >= pads.len() as u64 {
        return Err(DecError::InvalidRank);
    }
    let mut pairs: Vec<(u64, u64)> = pads.iter().enumerate().map(|(mu, &p)| (p, mu as u64)).collect();
    pairs.sort_unstable();
    Ok(pairs[rank as usize].1)
}

/// `Unshrink(h', rank)`.
pub fn unshrink<P: PrfOracle, W: WalkBackend>(
    params: &Params,
    h_prime: &RistrettoPoint,
    rank: u64,
    prf: &P,
    walk: &W,
    stats: Option<&mut WalkStats>,
) -> Result<u64, DecError> {
    if rank >= params.q {
        return Err(DecError::InvalidRank);
    }
    let pads = unshrink_pads(params, h_prime, prf, walk, stats)?;
    select_by_rank(&pads, rank)
}

/// `LHE.Dec`: for each slot compute `h'_l = [z_l] h_0` (Figure 3 typo fixed,
/// cf. Claim C.5) and run `Unshrink(h'_l, u_l)`.
pub fn decrypt<P: PrfOracle, W: WalkBackend>(
    sk: &SecretKey,
    ct: &CompressedCiphertext,
    prf: &P,
    walk: &W,
) -> Result<Vec<u64>, DecError> {
    decrypt_with_stats(sk, ct, prf, walk, None)
}

/// [`decrypt`] with optional walk statistics.
pub fn decrypt_with_stats<P: PrfOracle, W: WalkBackend>(
    sk: &SecretKey,
    ct: &CompressedCiphertext,
    prf: &P,
    walk: &W,
    mut stats: Option<&mut WalkStats>,
) -> Result<Vec<u64>, DecError> {
    let p = &sk.params;
    if ct.ranks.len() != p.t || sk.z.len() != p.t {
        return Err(DecError::WrongLength);
    }
    if ct.ranks.iter().any(|&u| u >= p.q) {
        return Err(DecError::InvalidRank);
    }
    let h0 = ct.h0.decompress().ok_or(DecError::InvalidPoint)?;
    let mu_pts = mu_points(p.q);
    let g_q = RistrettoPoint::mul_base(&Scalar::from(p.q));
    // Slot loop: independent outputs (Rayon seam).
    sk.z.iter()
        .zip(&ct.ranks)
        .map(|(z_l, &rank)| {
            let h_prime = h0 * z_l;
            let pads = unshrink_pads_inner(p, &h_prime, &mu_pts, &g_q, prf, walk, stats.as_deref_mut())?;
            select_by_rank(&pads, rank)
        })
        .collect()
}

/// Plaintext reference: output slot `j` is `f_j(x^{(0)}_j, ..., x^{(tau-1)}_j) mod q`.
pub fn plain_eval(functions: &[AffineFunction], inputs: &[Vec<u64>], q: u64) -> Vec<u64> {
    functions
        .iter()
        .enumerate()
        .map(|(j, f)| {
            let xs: Vec<u64> = inputs.iter().map(|x| x[j]).collect();
            f.eval_plain(&xs, q)
        })
        .collect()
}

/// Lifted plaintext evaluation `f_hat_j` over `Z` for every slot.
pub fn lifted_eval(functions: &[AffineFunction], inputs: &[Vec<u64>]) -> Vec<u128> {
    functions
        .iter()
        .enumerate()
        .map(|(j, f)| {
            let xs: Vec<u64> = inputs.iter().map(|x| x[j]).collect();
            f.eval_lifted(&xs)
        })
        .collect()
}
