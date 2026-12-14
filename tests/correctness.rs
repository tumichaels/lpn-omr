//! Four-layer verification suite for Construction C.3 (PLAN.md Section 6).
//!
//! * Layer 1 — white-box algebraic invariants (ciphertext layout, Eq. 16–17, Eq. 20).
//! * Layer 2 — independent minimal reference oracle.
//! * Layer 3 — differential backend equivalence, batch boundaries, deterministic
//!   aborts, cryptographic edge cases, serialization and allocator.
//! * Layer 4 — multi-trial correctness and wrong-key sanity.
//!
//! Run with `cargo test --release`.

use std::alloc::{GlobalAlloc, Layout};
use std::collections::HashSet;

use curve25519_dalek::constants::RISTRETTO_BASEPOINT_POINT as G;
use curve25519_dalek::ristretto::{CompressedRistretto, RistrettoPoint};
use curve25519_dalek::scalar::Scalar;
use curve25519_dalek::traits::Identity;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha20Rng;

use lpn_omr::alloc_stats::CountingAllocator;
use lpn_omr::lhe::{
    self, AbortReason, CompressedCiphertext, DecError, EvalKey, FreshCiphertext, SecretKey,
    SerError,
};
use lpn_omr::{AffineFunction, BatchedWalkBackend, NaiveWalkBackend, Params, PrfOracle, WalkBackend, WalkStats};

const BATCH_SIZES: [usize; 6] = [1, 2, 3, 7, 16, 128];

// ---------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------

fn rng(seed: u64) -> ChaCha20Rng {
    ChaCha20Rng::seed_from_u64(seed)
}

fn sc(x: u64) -> Scalar {
    Scalar::from(x)
}

/// Deterministic PRF for abort/boundary tests: zero exactly on a set of points.
struct MockPrf {
    hits: HashSet<[u8; 32]>,
}

impl MockPrf {
    fn new(points: &[RistrettoPoint]) -> Self {
        MockPrf {
            hits: points.iter().map(|p| p.compress().to_bytes()).collect(),
        }
    }
}

impl PrfOracle for MockPrf {
    fn is_zero(&self, point_bytes: &[u8; 32]) -> bool {
        self.hits.contains(point_bytes)
    }
}

/// A full random instance: keys, functions, inputs, randomizers and ciphertexts.
struct Instance {
    sk: SecretKey,
    ek: EvalKey,
    functions: Vec<AffineFunction>,
    inputs: Vec<Vec<u64>>,
    rands: Vec<Vec<Scalar>>,
    cts: Vec<FreshCiphertext>,
}

fn random_instance(p: &Params, rng: &mut ChaCha20Rng) -> Instance {
    let (sk, ek) = lhe::keygen(p, rng);
    let functions: Vec<_> = (0..p.t).map(|_| AffineFunction::random(p.q, p.tau, rng)).collect();
    let inputs: Vec<Vec<u64>> = (0..p.tau)
        .map(|_| (0..p.t).map(|_| rng.gen_range(0..p.q)).collect())
        .collect();
    instance_with(p, sk, ek, functions, inputs, rng)
}

fn instance_with(
    p: &Params,
    sk: SecretKey,
    ek: EvalKey,
    functions: Vec<AffineFunction>,
    inputs: Vec<Vec<u64>>,
    rng: &mut ChaCha20Rng,
) -> Instance {
    let rands: Vec<Vec<Scalar>> = (0..p.tau)
        .map(|_| (0..p.t).map(|_| Scalar::random(rng)).collect())
        .collect();
    let cts = inputs
        .iter()
        .zip(&rands)
        .map(|(x, r)| lhe::enc_with_randomness(&sk, x, r))
        .collect();
    Instance {
        sk,
        ek,
        functions,
        inputs,
        rands,
        cts,
    }
}

/// Eval + Dec with one backend, asserting correctness on success.
fn run_full<W: WalkBackend>(inst: &Instance, walk: &W) -> Result<(CompressedCiphertext, Vec<u64>), AbortReason> {
    let ct = lhe::eval(&inst.ek, &inst.functions, &inst.cts, &inst.ek.prf(), walk)?;
    let out = lhe::decrypt(&inst.sk, &ct, &inst.sk.prf(), walk).expect("Dec must succeed on non-bot ciphertexts");
    Ok((ct, out))
}

// ---------------------------------------------------------------------------
// Layer 1 — white-box algebraic invariants
// ---------------------------------------------------------------------------

#[test]
fn l1_ciphertext_layout() {
    for (t, q) in [(1usize, 3u64), (3, 5), (4, 2)] {
        let p = Params::new(2, 1, q, 2, t).unwrap();
        let mut r = rng(100 + t as u64);
        let (sk, _ek) = lhe::keygen(&p, &mut r);
        let mu: Vec<u64> = (0..t).map(|_| r.gen_range(0..q)).collect();
        let rs: Vec<Scalar> = (0..t).map(|_| Scalar::random(&mut r)).collect();
        let ct = lhe::enc_with_randomness(&sk, &mu, &rs);
        for j in 0..t {
            assert_eq!(ct[j].len(), t + 1);
            for l in 0..=t {
                // z_0 := 1 for the preamble column, z_l := sk.z[l-1] otherwise.
                let zl = if l == 0 { Scalar::ONE } else { sk.z[l - 1] };
                let diag = if l == j + 1 { sc(mu[j]) } else { Scalar::ZERO };
                let expected = G * (rs[j] * zl + diag);
                assert_eq!(ct[j][l], expected, "ct[{j}][{l}] mismatch (t={t})");
            }
        }
    }
}

#[test]
fn l1_lincomb_equations_16_17() {
    for (seed, (lambda, q, tau, t)) in [(1u64, (2u64, 3u64, 2usize, 2usize)), (2, (2, 5, 3, 3)), (3, (1, 7, 1, 1)), (4, (2, 2, 4, 5))] {
        let p = Params::new(lambda, 1, q, tau, t).unwrap();
        let mut r = rng(seed);
        let inst = random_instance(&p, &mut r);
        let pts = lhe::eval_lincomb(&inst.ek, &inst.functions, &inst.cts);

        // r = sum_{k,j} c_{j,k} r_{k,j} mod l
        let mut rr = Scalar::ZERO;
        for k in 0..tau {
            for j in 0..t {
                rr += sc(inst.functions[j].coeffs[k]) * inst.rands[k][j];
            }
        }
        assert_eq!(pts.h0, G * rr, "Eq. (16): h0 != [r]g");

        let fhat = lhe::lifted_eval(&inst.functions, &inst.inputs);
        for l in 1..=t {
            // f_hat_l = c_{l,0} + sum_k c_{l,k} x_l^(k)  (computed independently here)
            let f = &inst.functions[l - 1];
            let mut manual: u128 = f.c0 as u128;
            for k in 0..tau {
                manual += f.coeffs[k] as u128 * inst.inputs[k][l - 1] as u128;
            }
            assert_eq!(manual, fhat[l - 1]);
            assert!(manual < p.b_bound(), "f_hat must be < B");
            let expected = G * (rr * inst.sk.z[l - 1] + Scalar::from(manual));
            assert_eq!(pts.h[l - 1], expected, "Eq. (17): h_{l} mismatch");
        }
    }
}

#[test]
fn l1_equation_20_pad_shift() {
    let p = Params::new(4, 1, 3, 2, 2).unwrap();
    let walk = BatchedWalkBackend::default();
    let mut checked = 0;
    for seed in 0..12u64 {
        let mut r = rng(2000 + seed);
        let inst = random_instance(&p, &mut r);
        let prf = inst.ek.prf();
        let pts = lhe::eval_lincomb(&inst.ek, &inst.functions, &inst.cts);
        if lhe::shrink_check_e1(&inst.ek, &pts, &prf, &walk, None).is_err() {
            continue;
        }
        let mut all_pads = Vec::new();
        let mut bot = false;
        for h_l in &pts.h {
            match lhe::shrink_slot_pads(&inst.ek, h_l, &prf, &walk, None) {
                Ok(pads) if lhe::check_e3(&pads).is_ok() => all_pads.push(pads),
                _ => {
                    bot = true;
                    break;
                }
            }
        }
        if bot {
            continue;
        }
        checked += 1;
        let fhat = lhe::lifted_eval(&inst.functions, &inst.inputs);
        for l in 0..p.t {
            let h_prime = pts.h0 * inst.sk.z[l];
            let dpads = lhe::unshrink_pads(&p, &h_prime, &inst.sk.prf(), &walk, None).unwrap();
            let q = p.q;
            let v = (fhat[l] % q as u128) as u64;
            let offset = (fhat[l] / q as u128) as u64;
            for mu in 0..q {
                let idx = ((v + mu) % q) as usize;
                let wrap = u64::from(v + mu >= q);
                assert_eq!(
                    dpads[idx],
                    all_pads[l][mu as usize] + offset + wrap,
                    "Eq. (20) violated at slot {l}, mu {mu}"
                );
            }
            // And rank selection recovers v_l.
            let rank = lhe::rank_of_zero(&all_pads[l]);
            assert_eq!(lhe::select_by_rank(&dpads, rank).unwrap(), v);
        }
    }
    assert!(checked >= 6, "too few non-bot runs checked: {checked}");
}

// ---------------------------------------------------------------------------
// Layer 2 — independent minimal reference oracle
// ---------------------------------------------------------------------------

/// Unoptimised reference: naive scalar loops, no MSM, no basepoint tables,
/// no batching, no bit-packing. Index loops deliberately mirror the paper.
#[allow(clippy::needless_range_loop, clippy::assign_op_pattern, clippy::type_complexity)]
mod reference {
    use super::*;

    pub type Ct = Vec<Vec<RistrettoPoint>>;

    pub fn enc(z: &[Scalar], mu: &[u64], r: &[Scalar]) -> Ct {
        let t = z.len();
        (0..t)
            .map(|j| {
                let mut row = vec![G * r[j]];
                for l in 1..=t {
                    let m = if l == j + 1 { Scalar::from(mu[j]) } else { Scalar::ZERO };
                    row.push(G * (r[j] * z[l - 1] + m));
                }
                row
            })
            .collect()
    }

    fn zero(seed: &[u8; 32], tt: u128, p: &RistrettoPoint) -> bool {
        let h = blake3::keyed_hash(seed, p.compress().as_bytes());
        let mut b = [0u8; 16];
        b.copy_from_slice(&h.as_bytes()[0..16]);
        u128::from_le_bytes(b) % tt == 0
    }

    fn first_hit(seed: &[u8; 32], tt: u128, start: RistrettoPoint, step: RistrettoPoint, max: u64) -> Option<u64> {
        let mut p = start;
        for i in 0..=max {
            if zero(seed, tt, &p) {
                return Some(i);
            }
            p = p + step;
        }
        None
    }

    /// Returns (h_0..h_t, compressed h0 bytes, ranks) or the abort event name.
    pub fn eval(seed: &[u8; 32], p: &Params, fs: &[AffineFunction], cts: &[Ct]) -> Result<(Vec<RistrettoPoint>, [u8; 32], Vec<u64>), &'static str> {
        let (q, t, tt) = (p.q, p.t, p.t_param());
        let mut h = vec![RistrettoPoint::identity(); t + 1];
        for l in 0..=t {
            for k in 0..p.tau {
                for j in 0..t {
                    h[l] = h[l] + cts[k][j][l] * Scalar::from(fs[j].coeffs[k]);
                }
            }
            if l > 0 {
                h[l] = h[l] + G * Scalar::from(fs[l - 1].c0);
            }
        }
        for l in 1..=t {
            for b in 0..=(p.b_bound() as u64) {
                if zero(seed, tt, &(h[l] - G * Scalar::from(b))) {
                    return Err("E1");
                }
            }
        }
        let mut ranks = Vec::new();
        for l in 1..=t {
            let pads: Vec<u64> = (0..q)
                .map(|mu| first_hit(seed, tt, h[l] + G * Scalar::from(mu), G * Scalar::from(q), p.lambda_t() as u64))
                .collect::<Option<_>>()
                .ok_or("E2")?;
            for a in 0..pads.len() {
                for b in a + 1..pads.len() {
                    if pads[a].abs_diff(pads[b]) <= 1 {
                        return Err("E3");
                    }
                }
            }
            ranks.push(pads.iter().filter(|&&x| x < pads[0]).count() as u64);
        }
        Ok((h.clone(), h[0].compress().to_bytes(), ranks))
    }

    pub fn dec(seed: &[u8; 32], p: &Params, z: &[Scalar], h0: [u8; 32], ranks: &[u64]) -> Option<Vec<u64>> {
        let h0 = CompressedRistretto(h0).decompress()?;
        (0..p.t)
            .map(|l| {
                let hp = h0 * z[l];
                let mut pairs: Vec<(u64, u64)> = (0..p.q)
                    .map(|mu| first_hit(seed, p.t_param(), hp + G * Scalar::from(mu), G * Scalar::from(p.q), p.max_dec_steps() as u64).map(|pad| (pad, mu)))
                    .collect::<Option<_>>()?;
                pairs.sort();
                Some(pairs[ranks[l] as usize].1)
            })
            .collect()
    }
}

/// (params, key seed, function rows, inputs)
type FixedVector = (Params, u64, Vec<Vec<u64>>, Vec<Vec<u64>>);

#[test]
fn l2_reference_oracle_matches_library() {
    // Fixed deterministic vectors.
    let vectors: Vec<FixedVector> = vec![
        (Params::preset("smoke").unwrap(), 11, vec![vec![1, 2, 0], vec![2, 1, 1]], vec![vec![0, 2], vec![1, 1]]),
        (Params::preset("smoke").unwrap(), 12, vec![vec![0, 1, 1], vec![2, 2, 2]], vec![vec![2, 2], vec![2, 0]]),
        (Params::new(4, 1, 3, 1, 1).unwrap(), 13, vec![vec![1, 2]], vec![vec![2]]),
        (Params::new(4, 1, 5, 1, 1).unwrap(), 14, vec![vec![4, 3]], vec![vec![1]]),
    ];
    let mut successes = 0;
    for (p, seed, rows, inputs) in vectors {
        let mut r = rng(seed);
        // Explicit key material so the reference never touches library sampling.
        let mut prf_seed = [0u8; 32];
        r.fill(&mut prf_seed);
        let z: Vec<Scalar> = (0..p.t).map(|_| Scalar::random(&mut r)).collect();
        let rands: Vec<Vec<Scalar>> = (0..p.tau).map(|_| (0..p.t).map(|_| Scalar::random(&mut r)).collect()).collect();
        let row_refs: Vec<&[u64]> = rows.iter().map(|v| v.as_slice()).collect();
        let fs = AffineFunction::batch_from_arrays(&row_refs, p.q, p.tau, p.t);

        let sk = SecretKey { seed: prf_seed, z: z.clone(), params: p };
        let ek = sk.eval_key();
        let lib_cts: Vec<FreshCiphertext> = inputs.iter().zip(&rands).map(|(x, rr)| lhe::enc_with_randomness(&sk, x, rr)).collect();
        let ref_cts: Vec<reference::Ct> = inputs.iter().zip(&rands).map(|(x, rr)| reference::enc(&z, x, rr)).collect();
        for (lc, rc) in lib_cts.iter().zip(&ref_cts) {
            for j in 0..p.t {
                assert_eq!(&lc[j], rc[j].as_slice(), "fresh ciphertext row {j} differs");
            }
        }

        let pts = lhe::eval_lincomb(&ek, &fs, &lib_cts);
        let ref_out = reference::eval(&prf_seed, &p, &fs, &ref_cts);
        for walk_name in ["naive", "batched"] {
            let lib_out = match walk_name {
                "naive" => lhe::eval(&ek, &fs, &lib_cts, &ek.prf(), &NaiveWalkBackend),
                _ => lhe::eval(&ek, &fs, &lib_cts, &ek.prf(), &BatchedWalkBackend::default()),
            };
            match (&ref_out, &lib_out) {
                (Ok((h, h0, ranks)), Ok(ct)) => {
                    assert_eq!(h[0], pts.h0);
                    assert_eq!(&h[1..], pts.h.as_slice(), "intermediate h_l differ");
                    assert_eq!(ct.h0.to_bytes(), *h0);
                    assert_eq!(&ct.ranks, ranks);
                    let lib_dec = lhe::decrypt(&sk, ct, &sk.prf(), &BatchedWalkBackend::default()).unwrap();
                    let ref_dec = reference::dec(&prf_seed, &p, &z, *h0, ranks).unwrap();
                    assert_eq!(lib_dec, ref_dec);
                    assert_eq!(lib_dec, lhe::plain_eval(&fs, &inputs, p.q));
                }
                (Err(e), Err(a)) => assert_eq!(*e, a.to_string(), "abort kinds differ"),
                (a, b) => panic!("reference {a:?} vs library {b:?} disagree"),
            }
        }
        if ref_out.is_ok() {
            successes += 1;
        }
    }
    assert!(successes >= 2, "need at least two non-bot fixed vectors, got {successes}");
}

// ---------------------------------------------------------------------------
// Layer 3 — differential equivalence, boundaries, aborts, edges, ser, alloc
// ---------------------------------------------------------------------------

#[test]
fn l3_backend_equivalence_random_smoke() {
    let p = Params::preset("smoke").unwrap();
    let mut compared = 0;
    for seed in 0..3u64 {
        let inst = random_instance(&p, &mut rng(3000 + seed));
        let naive = run_full(&inst, &NaiveWalkBackend);
        for bs in BATCH_SIZES {
            let batched = run_full(&inst, &BatchedWalkBackend::new(bs));
            assert_eq!(naive, batched, "naive vs batched(bs={bs}) differ");
        }
        if let Ok((_, out)) = &naive {
            assert_eq!(*out, lhe::plain_eval(&inst.functions, &inst.inputs, p.q));
            compared += 1;
        }
        if compared >= 1 {
            break;
        }
    }
    assert!(compared >= 1);
}

#[test]
fn l3_walk_equivalence_random_prf() {
    let mut r = rng(77);
    let prf = lpn_omr::Blake3Prf::new([9u8; 32], 37);
    for &max_b in &[0u64, 1, 2, 5, 127, 128, 129, 300] {
        for _ in 0..8 {
            let start = RistrettoPoint::random(&mut r);
            let step = RistrettoPoint::random(&mut r);
            let mut sn = WalkStats::default();
            let n = NaiveWalkBackend.find_first_hit(&prf, start, step, max_b, Some(&mut sn));
            assert_eq!(NaiveWalkBackend.check_any_hit(&prf, start, step, max_b, None), n.is_some());
            for bs in BATCH_SIZES {
                let w = BatchedWalkBackend::new(bs);
                let mut sb = WalkStats::default();
                assert_eq!(w.find_first_hit(&prf, start, step, max_b, Some(&mut sb)), n, "bs={bs} max_b={max_b}");
                assert_eq!(sb, sn, "stats differ for bs={bs}");
                assert_eq!(w.check_any_hit(&prf, start, step, max_b, None), n.is_some());
            }
        }
    }
}

#[test]
fn l3_mock_boundary_hits() {
    let mut r = rng(78);
    for bs in BATCH_SIZES {
        let w = BatchedWalkBackend::new(bs);
        let max_b = 3 * bs as u64 + 4;
        let start = RistrettoPoint::random(&mut r);
        let step = RistrettoPoint::random(&mut r);
        let pt = |b: u64| start + step * sc(b);
        let mut targets = vec![0u64, bs as u64 - 1, bs as u64, max_b, max_b + 1];
        targets.dedup();
        for &b in &targets {
            let prf = MockPrf::new(&[pt(b)]);
            let expected = if b <= max_b { Some(b) } else { None };
            let n = NaiveWalkBackend.find_first_hit(&prf, start, step, max_b, None);
            let bt = w.find_first_hit(&prf, start, step, max_b, None);
            assert_eq!(n, expected, "naive, bs={bs}, hit at {b}");
            assert_eq!(bt, expected, "batched, bs={bs}, hit at {b}");
            assert_eq!(w.check_any_hit(&prf, start, step, max_b, None), expected.is_some());
            assert_eq!(NaiveWalkBackend.check_any_hit(&prf, start, step, max_b, None), expected.is_some());
        }
        // Two hits: the first one wins, even inside the same batch.
        let prf = MockPrf::new(&[pt(bs as u64 + 1), pt(bs as u64)]);
        assert_eq!(w.find_first_hit(&prf, start, step, max_b, None), Some(bs as u64));
        assert_eq!(NaiveWalkBackend.find_first_hit(&prf, start, step, max_b, None), Some(bs as u64));
        // max_b = 0 tests only the start point.
        let prf = MockPrf::new(&[pt(1)]);
        assert_eq!(w.find_first_hit(&prf, start, step, 0, None), None);
        let prf = MockPrf::new(&[pt(0)]);
        assert_eq!(w.find_first_hit(&prf, start, step, 0, None), Some(0));
        // Batch exactly filling max_b + 1 points.
        let prf = MockPrf::new(&[pt(bs as u64 - 1)]);
        assert_eq!(w.find_first_hit(&prf, start, step, bs as u64 - 1, None), Some(bs as u64 - 1));
        assert_eq!(w.find_first_hit(&prf, start, step, bs as u64 - 2 + u64::from(bs == 1), None), if bs == 1 { Some(0) } else { None });
    }
}

/// Tiny parameters so empty-mock walks terminate instantly.
fn tiny(t: usize) -> Params {
    Params::new(1, 1, 2, 1, t).unwrap()
}

fn shrink_both(inst: &Instance, prf: &MockPrf) -> Result<CompressedCiphertext, AbortReason> {
    let pts = lhe::eval_lincomb(&inst.ek, &inst.functions, &inst.cts);
    let a = lhe::shrink(&inst.ek, &pts, prf, &NaiveWalkBackend, None);
    for bs in BATCH_SIZES {
        assert_eq!(lhe::shrink(&inst.ek, &pts, prf, &BatchedWalkBackend::new(bs), None), a);
    }
    a
}

#[test]
fn l3_abort_e1() {
    let p = tiny(2);
    let inst = random_instance(&p, &mut rng(400));
    let pts = lhe::eval_lincomb(&inst.ek, &inst.functions, &inst.cts);
    let b = p.b_bound() as u64;
    for slot in 0..p.t {
        let h = pts.h[slot];
        // b = 0 and b = B (inclusive) trigger E1.
        for bb in [0, 1, b] {
            let prf = MockPrf::new(&[h - G * sc(bb)]);
            assert_eq!(shrink_both(&inst, &prf), Err(AbortReason::EventE1), "slot {slot}, b={bb}");
        }
        // b = B + 1 is outside the window: E1 passes, then the forward walks find nothing -> E2.
        let prf = MockPrf::new(&[h - G * sc(b + 1)]);
        assert!(lhe::shrink_check_e1(&inst.ek, &pts, &prf, &BatchedWalkBackend::default(), None).is_ok());
        assert_eq!(shrink_both(&inst, &prf), Err(AbortReason::EventE2));
    }
}

#[test]
fn l3_abort_e2() {
    let p = tiny(2);
    let inst = random_instance(&p, &mut rng(401));
    assert_eq!(shrink_both(&inst, &MockPrf::new(&[])), Err(AbortReason::EventE2));
    // Only mu = 0 of slot 1 has a hit: mu = 1 still runs dry.
    let pts = lhe::eval_lincomb(&inst.ek, &inst.functions, &inst.cts);
    let g_q = G * sc(p.q);
    let prf = MockPrf::new(&[pts.h[0] + g_q * sc(5)]);
    assert_eq!(shrink_both(&inst, &prf), Err(AbortReason::EventE2));
    // Single slot: hits exactly at lambda*T are found, lambda*T + 1 is not.
    let p1 = tiny(1);
    let inst1 = random_instance(&p1, &mut rng(404));
    let h = lhe::eval_lincomb(&inst1.ek, &inst1.functions, &inst1.cts).h[0];
    let lt = p1.lambda_t() as u64;
    let prf = MockPrf::new(&[h + g_q * sc(lt), h + G + g_q * sc(lt - 2)]);
    assert_eq!(shrink_both(&inst1, &prf).map(|c| c.ranks), Ok(vec![1]));
    let prf = MockPrf::new(&[h + g_q * sc(lt + 1), h + G + g_q * sc(lt - 2)]);
    assert_eq!(shrink_both(&inst1, &prf), Err(AbortReason::EventE2));
}

#[test]
fn l3_abort_e3_and_ranking() {
    let p = tiny(1);
    let inst = random_instance(&p, &mut rng(402));
    let pts = lhe::eval_lincomb(&inst.ek, &inst.functions, &inst.cts);
    let h = pts.h[0];
    let g_q = G * sc(p.q);
    let lt = p.lambda_t() as u64;
    let hits = |pad0: u64, pad1: u64| MockPrf::new(&[h + g_q * sc(pad0), h + G + g_q * sc(pad1)]);
    for (a, b) in [(5, 6), (6, 5), (5, 5), (2, 3), (lt, lt - 1)] {
        assert_eq!(shrink_both(&inst, &hits(a, b)), Err(AbortReason::EventE3), "pads ({a},{b})");
    }
    // Distance 2 is fine; rank of pad_0 among pads.
    let ok = shrink_both(&inst, &hits(5, 7)).unwrap();
    assert_eq!(ok.ranks, vec![0]);
    let ok = shrink_both(&inst, &hits(7, 5)).unwrap();
    assert_eq!(ok.ranks, vec![1]);
    let ok = shrink_both(&inst, &hits(lt, 0)).unwrap();
    assert_eq!(ok.ranks, vec![1]);
    assert_eq!(ok.h0, pts.h0.compress());
    // Pure helpers.
    assert_eq!(lhe::check_e3(&[10, 3, 7]), Ok(()));
    assert_eq!(lhe::check_e3(&[10, 3, 9]), Err(AbortReason::EventE3));
    assert_eq!(lhe::rank_of_zero(&[10, 3, 7]), 2);
    assert_eq!(lhe::rank_of_zero(&[1, 3, 7]), 0);
}

#[test]
fn l3_dec_errors() {
    let p = tiny(2);
    let inst = random_instance(&p, &mut rng(403));
    let pts = lhe::eval_lincomb(&inst.ek, &inst.functions, &inst.cts);
    let ct = CompressedCiphertext { h0: pts.h0.compress(), ranks: vec![0, 1] };
    let empty = MockPrf::new(&[]);
    assert_eq!(lhe::decrypt(&inst.sk, &ct, &empty, &NaiveWalkBackend), Err(DecError::ExceededMaxSteps));
    assert_eq!(lhe::decrypt(&inst.sk, &ct, &empty, &BatchedWalkBackend::default()), Err(DecError::ExceededMaxSteps));
    // A hit at exactly max_dec_steps is found; max_dec_steps + 1 is not.
    let hp = pts.h0 * inst.sk.z[0];
    let g_q = G * sc(p.q);
    let md = p.max_dec_steps() as u64;
    let prf = MockPrf::new(&[hp + g_q * sc(md), hp + G + g_q * sc(3)]);
    assert_eq!(lhe::unshrink_pads(&p, &hp, &prf, &BatchedWalkBackend::new(7), None), Ok(vec![md, 3]));
    assert_eq!(lhe::unshrink_pads(&p, &hp, &prf, &NaiveWalkBackend, None), Ok(vec![md, 3]));
    let prf = MockPrf::new(&[hp + g_q * sc(md + 1), hp + G + g_q * sc(3)]);
    assert_eq!(lhe::unshrink_pads(&p, &hp, &prf, &BatchedWalkBackend::new(7), None), Err(DecError::ExceededMaxSteps));
    // Malformed ciphertexts.
    let bad = CompressedCiphertext { h0: CompressedRistretto([0xff; 32]), ranks: vec![0, 0] };
    assert_eq!(lhe::decrypt(&inst.sk, &bad, &empty, &NaiveWalkBackend), Err(DecError::InvalidPoint));
    let bad = CompressedCiphertext { h0: pts.h0.compress(), ranks: vec![0, 2] };
    assert_eq!(lhe::decrypt(&inst.sk, &bad, &empty, &NaiveWalkBackend), Err(DecError::InvalidRank));
    let bad = CompressedCiphertext { h0: pts.h0.compress(), ranks: vec![0] };
    assert_eq!(lhe::decrypt(&inst.sk, &bad, &empty, &NaiveWalkBackend), Err(DecError::WrongLength));
}

/// Retry fresh keys until Eval is non-bot, then check Dec against plaintext.
fn assert_correct_some_seed(p: &Params, functions: &[AffineFunction], inputs: &[Vec<u64>], base_seed: u64) -> lhe::EvalPoints {
    let walk = BatchedWalkBackend::default();
    for s in 0..20 {
        let mut r = rng(base_seed + s);
        let (sk, ek) = lhe::keygen(p, &mut r);
        let inst = instance_with(p, sk, ek, functions.to_vec(), inputs.to_vec(), &mut r);
        let pts = lhe::eval_lincomb(&inst.ek, &inst.functions, &inst.cts);
        if let Ok((_, out)) = run_full(&inst, &walk) {
            assert_eq!(out, lhe::plain_eval(functions, inputs, p.q));
            return pts;
        }
    }
    panic!("all 20 seeds aborted");
}

#[test]
fn l3_edge_all_zero() {
    let p = Params::preset("smoke").unwrap();
    let zero_fs = vec![AffineFunction::from_slice(&[0, 0, 0], p.q, p.tau); p.t];
    let zero_in = vec![vec![0u64; p.t]; p.tau];
    let pts = assert_correct_some_seed(&p, &zero_fs, &zero_in, 500);
    assert_eq!(pts.h0, RistrettoPoint::identity(), "all-zero functions must give h0 = identity");
    assert!(pts.h.iter().all(|h| *h == RistrettoPoint::identity()));
    // All-zero inputs with non-zero functions: output = c0.
    let fs = AffineFunction::batch_from_arrays(&[&[2, 1, 2], &[1, 2, 2]], p.q, p.tau, p.t);
    assert_correct_some_seed(&p, &fs, &zero_in, 520);
}

#[test]
fn l3_edge_max_values() {
    let p = Params::new(2, 1, 5, 2, 2).unwrap();
    let m = p.q - 1;
    let fs = vec![AffineFunction::from_slice(&[m, m, m], p.q, p.tau); p.t];
    let inputs = vec![vec![m; p.t]; p.tau];
    for f in lhe::lifted_eval(&fs, &inputs) {
        assert!(f < p.b_bound(), "f_hat = {f} must be < B = {}", p.b_bound());
        assert_eq!(f, (m + p.tau as u64 * m * m) as u128);
    }
    assert_correct_some_seed(&p, &fs, &inputs, 600);
}

#[test]
fn l3_edge_constant_terms_and_slot_counts() {
    for t in [1usize, 3] {
        let p = Params::new(4, 1, 3, 2, t).unwrap();
        let mut r = rng(700 + t as u64);
        let fs: Vec<AffineFunction> = (0..t)
            .map(|_| {
                let mut f = AffineFunction::random(p.q, p.tau, &mut r);
                f.c0 = r.gen_range(1..p.q); // force a non-zero constant term
                f
            })
            .collect();
        let inputs: Vec<Vec<u64>> = (0..p.tau).map(|_| (0..t).map(|_| r.gen_range(0..p.q)).collect()).collect();
        assert_correct_some_seed(&p, &fs, &inputs, 710 + 100 * t as u64);
    }
}

#[test]
fn l3_serialization_roundtrip() {
    let mut r = rng(800);
    for q in [2u64, 3, 4, 5, 7, 16, 257] {
        for t in [1usize, 2, 7, 8, 9, 17] {
            for _ in 0..4 {
                let ct = CompressedCiphertext {
                    h0: RistrettoPoint::random(&mut r).compress(),
                    ranks: (0..t).map(|_| r.gen_range(0..q)).collect(),
                };
                let bytes = ct.to_bytes(q);
                let bpr = (u64::BITS - (q - 1).leading_zeros()) as usize;
                assert_eq!(bytes.len(), 32 + (t * bpr).div_ceil(8), "q={q} t={t}");
                assert_eq!(CompressedCiphertext::from_bytes(&bytes, q, t), Ok(ct.clone()));
                // Extreme ranks.
                let ext = CompressedCiphertext { h0: ct.h0, ranks: vec![q - 1; t] };
                assert_eq!(CompressedCiphertext::from_bytes(&ext.to_bytes(q), q, t), Ok(ext));
                // Wrong length.
                assert!(matches!(
                    CompressedCiphertext::from_bytes(&bytes[..bytes.len() - 1], q, t),
                    Err(SerError::WrongLength { .. })
                ));
                let mut longer = bytes.clone();
                longer.push(0);
                assert!(matches!(CompressedCiphertext::from_bytes(&longer, q, t), Err(SerError::WrongLength { .. })));
                // Non-zero padding bits (only when the final byte has padding).
                if (t * bpr) % 8 != 0 {
                    let mut pad = bytes.clone();
                    *pad.last_mut().unwrap() |= 0x80;
                    assert_eq!(CompressedCiphertext::from_bytes(&pad, q, t), Err(SerError::NonZeroPadding));
                }
            }
        }
    }
    // Rank out of range: q = 3 uses 2 bits, pattern 0b11 = 3 is invalid.
    let mut bytes = vec![0u8; 33];
    bytes[32] = 0b11;
    assert!(matches!(CompressedCiphertext::from_bytes(&bytes, 3, 1), Err(SerError::RankOutOfRange { slot: 0, rank: 3 })));
}

#[test]
fn l3_counting_allocator() {
    let a = CountingAllocator::new();
    assert_eq!((a.current(), a.peak()), (0, 0));
    unsafe {
        // alloc
        let l100 = Layout::from_size_align(100, 8).unwrap();
        let p1 = a.alloc(l100);
        assert!(!p1.is_null());
        assert_eq!((a.current(), a.peak()), (100, 100));
        // alloc_zeroed
        let l50 = Layout::from_size_align(50, 8).unwrap();
        let p2 = a.alloc_zeroed(l50);
        assert!(std::slice::from_raw_parts(p2, 50).iter().all(|&b| b == 0));
        assert_eq!((a.current(), a.peak()), (150, 150));
        // realloc grow
        let p1 = a.realloc(p1, l100, 400);
        assert_eq!((a.current(), a.peak()), (450, 450));
        // realloc shrink
        let l400 = Layout::from_size_align(400, 8).unwrap();
        let p1 = a.realloc(p1, l400, 10);
        assert_eq!((a.current(), a.peak()), (60, 450));
        // reset_peak sets PEAK = CURRENT
        assert_eq!(a.reset_peak(), 60);
        assert_eq!(a.peak(), 60);
        // dealloc
        a.dealloc(p1, Layout::from_size_align(10, 8).unwrap());
        a.dealloc(p2, l50);
        assert_eq!((a.current(), a.peak()), (0, 60));

        // Vec-style growth (amortised doubling) followed by shrink_to_fit and drop.
        let base = a.reset_peak();
        let mut cap = 8usize;
        let mut ptr = a.alloc(Layout::array::<u64>(cap).unwrap());
        while cap < 4096 {
            let old = Layout::array::<u64>(cap).unwrap();
            cap *= 2;
            ptr = a.realloc(ptr, old, cap * 8);
            assert!(!ptr.is_null());
            assert_eq!(a.current(), base + cap * 8);
        }
        assert_eq!(a.peak(), base + 4096 * 8);
        let old = Layout::array::<u64>(cap).unwrap();
        ptr = a.realloc(ptr, old, 3 * 8); // shrink_to_fit(3)
        assert_eq!(a.current(), base + 24);
        a.dealloc(ptr, Layout::array::<u64>(3).unwrap());
        assert_eq!(a.current(), base, "allocator drifted");
        assert_eq!(a.peak(), base + 4096 * 8);
        assert_eq!(a.reset_peak(), base);
        assert_eq!(a.peak() - base, 0, "peak delta must reset to zero");
    }
}

// ---------------------------------------------------------------------------
// Layer 4 — multi-trial correctness and wrong-key sanity
// ---------------------------------------------------------------------------

#[test]
fn l4_multi_trial_correctness() {
    let p = Params::new(4, 1, 3, 1, 1).unwrap();
    assert_eq!((p.b_bound(), p.t_param()), (18, 4104));
    let walk = BatchedWalkBackend::default();
    let trials = 500;
    let (mut ok, mut mismatches) = (0u32, 0u32);
    let (mut e1, mut e2, mut e3) = (0u32, 0u32, 0u32);
    let mut r = rng(9000);
    for _ in 0..trials {
        let inst = random_instance(&p, &mut r);
        match lhe::eval(&inst.ek, &inst.functions, &inst.cts, &inst.ek.prf(), &walk) {
            Ok(ct) => {
                let out = lhe::decrypt(&inst.sk, &ct, &inst.sk.prf(), &walk);
                if out.as_ref().ok() == Some(&lhe::plain_eval(&inst.functions, &inst.inputs, p.q)) {
                    ok += 1;
                } else {
                    mismatches += 1;
                }
            }
            Err(AbortReason::EventE1) => e1 += 1,
            Err(AbortReason::EventE2) => e2 += 1,
            Err(AbortReason::EventE3) => e3 += 1,
        }
    }
    let aborts = e1 + e2 + e3;
    let rate = aborts as f64 / trials as f64;
    eprintln!("l4: ok={ok} mismatches={mismatches} aborts={aborts} (E1={e1} E2={e2} E3={e3}) rate={rate:.4}");
    assert_eq!(mismatches, 0, "silent decryption mismatches");
    assert_eq!(ok + aborts, trials);
    assert!(rate < 1.0 / (p.lambda as f64).powi(p.c as i32), "abort rate {rate} exceeds lambda^-c");
}

#[test]
fn l4_wrong_key_fails() {
    let p = Params::new(4, 1, 3, 1, 4).unwrap();
    let walk = BatchedWalkBackend::default();
    let mut checked = 0;
    for seed in 0..8u64 {
        let mut r = rng(9500 + seed);
        let inst = random_instance(&p, &mut r);
        let Ok(ct) = lhe::eval(&inst.ek, &inst.functions, &inst.cts, &inst.ek.prf(), &walk) else {
            continue;
        };
        let truth = lhe::plain_eval(&inst.functions, &inst.inputs, p.q);
        assert_eq!(lhe::decrypt(&inst.sk, &ct, &inst.sk.prf(), &walk).unwrap(), truth);
        let wrong = SecretKey {
            seed: inst.sk.seed,
            z: (0..p.t).map(|_| Scalar::random(&mut r)).collect(),
            params: p,
        };
        let got = lhe::decrypt(&wrong, &ct, &wrong.prf(), &walk);
        assert_ne!(got.as_ref().ok(), Some(&truth), "wrong key recovered the plaintext (seed {seed})");
        checked += 1;
        if checked == 4 {
            break;
        }
    }
    assert!(checked >= 3, "too few non-bot trials: {checked}");
}
