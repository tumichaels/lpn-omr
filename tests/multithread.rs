//! Multithreading verification suite (PLAN_MT.md Section 7).
//!
//! * Bit-for-bit cross-mode equivalence (`None` / `Level1` / `Level2`).
//! * Level 2 chunk-boundary and out-of-order multi-hit tests (`MockPrf`).
//! * Deterministic double-abort parity.
//! * `WalkStats` parity and concurrent `CountingAllocator` sanity.
//!
//! Run with `cargo test --release`.

use std::alloc::{GlobalAlloc, Layout};
use std::collections::HashSet;

use curve25519_dalek::constants::RISTRETTO_BASEPOINT_POINT as G;
use curve25519_dalek::ristretto::RistrettoPoint;
use curve25519_dalek::scalar::Scalar;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha20Rng;
use rayon::ThreadPool;
use rayon::prelude::*;

use lpn_omr::alloc_stats::CountingAllocator;
use lpn_omr::lhe::{self, AbortReason, CompressedCiphertext, EvalKey, FreshCiphertext, SecretKey};
use lpn_omr::parallel::{self, ExecutionMode};
use lpn_omr::walk::parallel_batched::parallel_batched_find_first_hit;
use lpn_omr::{AffineFunction, BatchedWalkBackend, NaiveWalkBackend, Params, PrfOracle, WalkBackend, WalkStats};

const THREADS: [usize; 4] = [1, 2, 4, 8];
const CHUNKS: [u64; 5] = [1, 7, 64, 1024, 8192];
const BATCHES: [usize; 3] = [1, 7, 128];

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn pool(n: usize) -> ThreadPool {
    rayon::ThreadPoolBuilder::new().num_threads(n).build().expect("thread pool")
}

fn pools() -> Vec<ThreadPool> {
    THREADS.iter().map(|&n| pool(n)).collect()
}

fn sc(x: u64) -> Scalar {
    Scalar::from(x)
}

/// Deterministic PRF: zero exactly on a set of points.
struct MockPrf {
    hits: HashSet<[u8; 32]>,
}

impl MockPrf {
    fn new(points: &[RistrettoPoint]) -> Self {
        MockPrf { hits: points.iter().map(|p| p.compress().to_bytes()).collect() }
    }
}

impl PrfOracle for MockPrf {
    fn is_zero(&self, point_bytes: &[u8; 32]) -> bool {
        self.hits.contains(point_bytes)
    }
}

struct Setup {
    sk: SecretKey,
    ek: EvalKey,
    functions: Vec<AffineFunction>,
    inputs: Vec<Vec<u64>>,
    master_seed: [u8; 32],
}

fn setup(p: &Params, seed: u64) -> Setup {
    let mut rng = ChaCha20Rng::seed_from_u64(seed);
    let functions: Vec<_> = (0..p.t).map(|_| AffineFunction::random(p.q, p.tau, &mut rng)).collect();
    let inputs: Vec<Vec<u64>> = (0..p.tau).map(|_| (0..p.t).map(|_| rng.gen_range(0..p.q)).collect()).collect();
    let (sk, ek) = lhe::keygen(p, &mut rng);
    let master_seed: [u8; 32] = rng.r#gen();
    Setup { sk, ek, functions, inputs, master_seed }
}

/// Everything observable from one Enc -> Eval -> Dec pipeline.
#[derive(Debug, PartialEq, Eq)]
struct Outcome {
    fresh: Vec<FreshCiphertext>,
    eval: Result<CompressedCiphertext, AbortReason>,
    dec: Option<Vec<u64>>,
}

fn run<W: WalkBackend>(s: &Setup, walk: &W, exec: &ExecutionMode<'_>, stats: Option<&mut WalkStats>) -> Outcome {
    let mut stats = stats;
    let fresh = parallel::enc_batch(&s.sk, &s.inputs, s.master_seed, exec);
    let eval = parallel::eval_mode(&s.ek, &s.functions, &fresh, &s.ek.prf(), walk, exec, stats.as_deref_mut());
    let dec = eval.as_ref().ok().map(|ct| {
        parallel::decrypt_mode(&s.sk, ct, &s.sk.prf(), walk, exec, stats).expect("Dec of a non-bot ciphertext")
    });
    if let Some(out) = &dec {
        assert_eq!(*out, lhe::plain_eval(&s.functions, &s.inputs, s.sk.params.q));
    }
    Outcome { fresh, eval, dec }
}

/// Reference: single-threaded, batched backend.
fn reference(s: &Setup) -> Outcome {
    run(s, &BatchedWalkBackend::default(), &ExecutionMode::None, None)
}

/// Assert Level1 (every thread count) and Level2 (every thread count,
/// `chunks` x `BATCHES`) match the single-threaded reference bit for bit.
fn assert_all_modes_match(p: &Params, seeds: std::ops::Range<u64>, chunks: &[u64]) -> usize {
    let pools = pools();
    let mut aborts = 0;
    for seed in seeds {
        let s = setup(p, seed);
        let want = reference(&s);
        aborts += want.eval.is_err() as usize;
        // None with the naive backend too.
        assert_eq!(run(&s, &NaiveWalkBackend, &ExecutionMode::None, None), want, "none/naive seed {seed}");
        for pl in &pools {
            let n = pl.current_num_threads();
            let l1 = ExecutionMode::Level1 { pool: pl };
            assert_eq!(run(&s, &BatchedWalkBackend::default(), &l1, None), want, "level1/batched x{n} seed {seed}");
            assert_eq!(run(&s, &NaiveWalkBackend, &l1, None), want, "level1/naive x{n} seed {seed}");
            for &chunk_size in chunks {
                for bs in BATCHES {
                    let l2 = ExecutionMode::Level2 { pool: pl, chunk_size };
                    assert_eq!(
                        run(&s, &BatchedWalkBackend::new(bs), &l2, None),
                        want,
                        "level2 x{n} chunk {chunk_size} batch {bs} seed {seed}"
                    );
                }
            }
        }
    }
    aborts
}

// ---------------------------------------------------------------------------
// 1. Bit-for-bit cross-mode equivalence
// ---------------------------------------------------------------------------

#[test]
fn enc_batch_matches_spec_and_is_mode_independent() {
    let p = Params::preset("smoke").unwrap();
    let s = setup(&p, 7);
    let want: Vec<_> = (0..p.tau)
        .map(|k| {
            let ct_seed = *blake3::keyed_hash(&s.master_seed, &(k as u64).to_le_bytes()).as_bytes();
            lhe::encrypt(&s.sk, &s.inputs[k], &mut ChaCha20Rng::from_seed(ct_seed))
        })
        .collect();
    assert_eq!(parallel::enc_batch(&s.sk, &s.inputs, s.master_seed, &ExecutionMode::None), want);
    for pl in pools() {
        assert_eq!(parallel::enc_batch(&s.sk, &s.inputs, s.master_seed, &ExecutionMode::Level1 { pool: &pl }), want);
        assert_eq!(parallel::enc_batch(&s.sk, &s.inputs, s.master_seed, &ExecutionMode::level2(&pl)), want);
    }
    // Different master seeds give different ciphertexts.
    assert_ne!(parallel::enc_batch(&s.sk, &s.inputs, [9u8; 32], &ExecutionMode::None), want);
}

#[test]
fn cross_mode_equivalence_smoke() {
    // Large chunks on the `smoke` preset (walks of ~T = 24192 steps).
    let p = Params::preset("smoke").unwrap();
    assert_all_modes_match(&p, 0..2, &[64, 1024, 8192]);
}

#[test]
fn cross_mode_equivalence_smoke_small_chunks() {
    // Tiny chunks (one scalar multiplication per 1 or 7 steps) on a
    // reduced-lambda parameter set so the full matrix stays fast.
    let p = Params::new(1, 1, 3, 2, 2).unwrap();
    assert_all_modes_match(&p, 0..3, &CHUNKS);
}

#[test]
fn cross_mode_equivalence_includes_aborts() {
    // Tiny parameters abort often (E1 / E3); parity must cover bot outputs too.
    let p = Params::new(1, 1, 2, 1, 2).unwrap();
    let aborts = assert_all_modes_match(&p, 0..24, &[1, 7, 8192]);
    assert!(aborts > 0, "expected at least one abort among the seeds");
}

#[test]
fn lincomb_and_dec_identical_across_modes() {
    let p = Params::preset("smoke").unwrap();
    let s = setup(&p, 11);
    let cts = parallel::enc_batch(&s.sk, &s.inputs, s.master_seed, &ExecutionMode::None);
    let want = lhe::eval_lincomb(&s.ek, &s.functions, &cts);
    for pl in pools() {
        for exec in [ExecutionMode::Level1 { pool: &pl }, ExecutionMode::level2(&pl)] {
            assert_eq!(parallel::eval_lincomb_mode(&s.ek, &s.functions, &cts, &exec), want);
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Level 2 chunk boundaries and out-of-order multi-hit race
// ---------------------------------------------------------------------------

fn walk_base() -> (RistrettoPoint, RistrettoPoint) {
    (G * sc(123_456_789), G * sc(3))
}

#[test]
fn level2_chunk_boundary_hits() {
    let (start, step) = walk_base();
    let pt = |b: u64| start + step * sc(b);
    for pl in pools() {
        for cs in [1u64, 7, 64] {
            let max_b = 10 * cs + 5;
            for bs in BATCHES {
                let find = |prf: &MockPrf| {
                    parallel_batched_find_first_hit(&pl, prf, start, step, max_b, bs, cs, None)
                };
                for b in [0, cs - 1, cs, cs + 1, max_b] {
                    assert_eq!(find(&MockPrf::new(&[pt(b)])), Some(b), "cs {cs} bs {bs} b {b}");
                    // Agrees with the sequential backends.
                    let prf = MockPrf::new(&[pt(b)]);
                    assert_eq!(BatchedWalkBackend::new(bs).find_first_hit(&prf, start, step, max_b, None), Some(b));
                }
                // max_b + 1 is outside the window.
                assert_eq!(find(&MockPrf::new(&[pt(max_b + 1)])), None, "cs {cs} bs {bs} max_b+1");
                assert_eq!(find(&MockPrf::new(&[])), None);
                // max_b = 0: only b = 0 is tested.
                let prf = MockPrf::new(&[pt(0)]);
                assert_eq!(parallel_batched_find_first_hit(&pl, &prf, start, step, 0, bs, cs, None), Some(0));
                let prf = MockPrf::new(&[pt(1)]);
                assert_eq!(parallel_batched_find_first_hit(&pl, &prf, start, step, 0, bs, cs, None), None);
            }
        }
    }
}

#[test]
fn level2_out_of_order_multi_hit_race() {
    let (start, step) = walk_base();
    let pt = |b: u64| start + step * sc(b);
    let pl = pool(8);
    for cs in [1u64, 7, 64, 1024] {
        let early = cs + 2;
        let late = 5 * cs + 3;
        let prf = MockPrf::new(&[pt(late), pt(early)]);
        let max_b = 8 * cs + 1;
        for trial in 0..50 {
            for bs in BATCHES {
                let mut st = WalkStats::default();
                let got = parallel_batched_find_first_hit(&pl, &prf, start, step, max_b, bs, cs, Some(&mut st));
                assert_eq!(got, Some(early), "cs {cs} bs {bs} trial {trial}");
                assert_eq!(st.walks, 1);
                assert!(st.prf_evals > early, "must evaluate at least early + 1 = {} points", early + 1);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Deterministic double-abort parity
// ---------------------------------------------------------------------------

fn tiny(t: usize) -> Params {
    Params::new(1, 1, 2, 1, t).unwrap()
}

/// `Shrink` result under every mode; all must be equal.
fn shrink_all_modes(ek: &EvalKey, pts: &lhe::EvalPoints, prf: &MockPrf) -> Result<CompressedCiphertext, AbortReason> {
    let want = lhe::shrink(ek, pts, prf, &BatchedWalkBackend::default(), None);
    assert_eq!(lhe::shrink(ek, pts, prf, &NaiveWalkBackend, None), want);
    for pl in pools() {
        let n = pl.current_num_threads();
        let l1 = ExecutionMode::Level1 { pool: &pl };
        assert_eq!(parallel::shrink_mode(ek, pts, prf, &NaiveWalkBackend, &l1, None), want, "level1 naive x{n}");
        assert_eq!(parallel::shrink_mode(ek, pts, prf, &BatchedWalkBackend::default(), &l1, None), want, "level1 x{n}");
        for cs in CHUNKS {
            for bs in BATCHES {
                let l2 = ExecutionMode::Level2 { pool: &pl, chunk_size: cs };
                assert_eq!(
                    parallel::shrink_mode(ek, pts, prf, &BatchedWalkBackend::new(bs), &l2, None),
                    want,
                    "level2 x{n} cs {cs} bs {bs}"
                );
            }
        }
    }
    want
}

#[test]
fn double_abort_parity() {
    let p = tiny(2);
    let s = setup(&p, 500);
    let cts = parallel::enc_batch(&s.sk, &s.inputs, s.master_seed, &ExecutionMode::None);
    let pts = lhe::eval_lincomb(&s.ek, &s.functions, &cts);
    let g_q = G * sc(p.q);
    // E3 hits for a slot: pads 5 and 6 (distance 1). E2: no hits at all.
    let e3 = |h: RistrettoPoint| vec![h + g_q * sc(5), h + G + g_q * sc(6)];
    // Slot 0 -> E3, slot 1 -> E2: sequential order reports E3.
    let prf = MockPrf::new(&e3(pts.h[0]));
    assert_eq!(shrink_all_modes(&s.ek, &pts, &prf), Err(AbortReason::EventE3));
    // Slot 0 -> E2, slot 1 -> E3: sequential order reports E2.
    let prf = MockPrf::new(&e3(pts.h[1]));
    assert_eq!(shrink_all_modes(&s.ek, &pts, &prf), Err(AbortReason::EventE2));
    // Both fine with ranks; slot 1 E3 only.
    let mut hits = vec![pts.h[0] + g_q * sc(9), pts.h[0] + G + g_q * sc(3)];
    hits.extend(e3(pts.h[1]));
    assert_eq!(shrink_all_modes(&s.ek, &pts, &MockPrf::new(&hits)), Err(AbortReason::EventE3));
    let mut hits = vec![pts.h[0] + g_q * sc(9), pts.h[0] + G + g_q * sc(3)];
    hits.extend([pts.h[1] + g_q * sc(2), pts.h[1] + G + g_q * sc(20)]);
    assert_eq!(shrink_all_modes(&s.ek, &pts, &MockPrf::new(&hits)).map(|c| c.ranks), Ok(vec![1, 0]));
    // E1 in slot 1 (b = B, inclusive) beats E3 in slot 0; b = B + 1 is outside.
    let b = p.b_steps();
    let mut hits = e3(pts.h[0]);
    hits.push(pts.h[1] - G * sc(b));
    assert_eq!(shrink_all_modes(&s.ek, &pts, &MockPrf::new(&hits)), Err(AbortReason::EventE1));
    let mut hits = e3(pts.h[0]);
    hits.push(pts.h[1] - G * sc(b + 1));
    assert_eq!(shrink_all_modes(&s.ek, &pts, &MockPrf::new(&hits)), Err(AbortReason::EventE3));
}

// ---------------------------------------------------------------------------
// 4. WalkStats parity and concurrent CountingAllocator
// ---------------------------------------------------------------------------

#[test]
fn walk_stats_parity() {
    let p = Params::preset("smoke").unwrap();
    let walk = BatchedWalkBackend::default();
    let mut checked = 0;
    for seed in 0..6u64 {
        let s = setup(&p, seed);
        let mut want = WalkStats::default();
        let ref_out = run(&s, &walk, &ExecutionMode::None, Some(&mut want));
        if ref_out.eval.is_err() {
            continue;
        }
        checked += 1;
        assert_eq!(want.walks, 2 * (p.t + p.t * p.q as usize) as u64 - p.t as u64);
        for pl in pools() {
            let mut l1 = WalkStats::default();
            assert_eq!(run(&s, &walk, &ExecutionMode::Level1 { pool: &pl }, Some(&mut l1)), ref_out);
            assert_eq!(l1, want, "Level1 stats must match None exactly");
            for cs in [64u64, 8192] {
                let mut l2 = WalkStats::default();
                let exec = ExecutionMode::Level2 { pool: &pl, chunk_size: cs };
                assert_eq!(run(&s, &walk, &exec, Some(&mut l2)), ref_out);
                assert_eq!(l2.walks, want.walks);
                assert_eq!((l2.pad_sum, l2.pad_count, l2.pad_max), (want.pad_sum, want.pad_count, want.pad_max));
                assert!(l2.prf_evals >= want.prf_evals, "Level2 evals {} < minimum {}", l2.prf_evals, want.prf_evals);
            }
        }
    }
    assert!(checked > 0);
}

#[test]
fn counting_allocator_concurrent() {
    let a = CountingAllocator::new();
    let base = a.reset_peak();
    let pl = pool(8);
    pl.install(|| {
        (0..64u64).into_par_iter().for_each(|i| unsafe {
            // Vec-style growth by doubling, then shrink and free.
            let mut cap = 4usize + i as usize;
            let mut ptr = a.alloc(Layout::array::<u64>(cap).unwrap());
            assert!(!ptr.is_null());
            for _ in 0..8 {
                let old = Layout::array::<u64>(cap).unwrap();
                cap *= 2;
                ptr = a.realloc(ptr, old, cap * 8);
                assert!(!ptr.is_null());
            }
            let z = a.alloc_zeroed(Layout::from_size_align(256, 8).unwrap());
            assert!(std::slice::from_raw_parts(z, 256).iter().all(|&b| b == 0));
            let old = Layout::array::<u64>(cap).unwrap();
            ptr = a.realloc(ptr, old, 24);
            // CURRENT can never underflow (would wrap to a huge value).
            assert!(a.current() < 1 << 30, "CURRENT underflowed: {}", a.current());
            a.dealloc(ptr, Layout::from_size_align(24, 8).unwrap());
            a.dealloc(z, Layout::from_size_align(256, 8).unwrap());
        });
    });
    assert_eq!(a.current(), base, "allocator drifted under concurrency");
    assert!(a.peak() >= base + (4 << 8) * 8, "peak must cover at least one fully grown buffer");
    assert_eq!(a.reset_peak(), base);
}
