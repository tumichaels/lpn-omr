# lpn-omr — Packed ElGamal LHE over Z_q with compression (Construction C.3)

A Rust implementation and single-threaded benchmark of the packed ElGamal
linearly homomorphic encryption scheme over `Z_q` with ciphertext compression
from Section 4.2 / Appendix C.3 of *Somewhat Homomorphic Encryption from Linear
Homomorphism and Sparse LPN* (ePrint 2024/1760), over Ristretto255.

Parameters follow the paper verbatim:

```
B = q^2 (tau + 1)
T = 6 lambda^c q^2 t (B + 1)
```

## Build & test

```sh
cargo build --release
cargo test --release          # 4-layer verification suite (~15 s)
```

Always use `--release`; debug builds print a warning and are ~30x slower.

## Library layout

| Module | Contents |
| --- | --- |
| `params` | `Params::new(lambda, c, q, tau, t)` with checked `u128` math; presets |
| `prf` | `PrfOracle` trait, `Blake3Prf` (keyed BLAKE3, exact `1/T` zero test) |
| `affine` | `AffineFunction::{from_slice, batch_from_arrays, eval_plain, eval_lifted}` |
| `walk` | `WalkBackend` trait; `NaiveWalkBackend`, `BatchedWalkBackend` (one file each) |
| `lhe` | `keygen`, `encrypt`, `eval` (`eval_lincomb` + `Shrink`), `decrypt` (`Unshrink`) |
| `metrics` | timing aggregation, size reports, console tables, CSV |
| `alloc_stats` | resettable `CountingAllocator` (installed only in `src/bin/bench.rs`) |

Semantics: with `tau` input vectors `x^(0..tau)`, each holding `t` slots, output
slot `j` is `f_j(x^(0)_j, ..., x^(tau-1)_j) = c_{j,0} + sum_k c_{j,k} x^(k)_j mod q`.

```rust
use lpn_omr::*;
use rand::SeedableRng;

let p = Params::preset("smoke").unwrap();
let mut rng = rand_chacha::ChaCha20Rng::seed_from_u64(1);
let (sk, ek) = keygen(&p, &mut rng);
let fs = AffineFunction::batch_from_arrays(&[&[1, 2, 0], &[2, 1, 1]], p.q, p.tau, p.t);
let cts = vec![encrypt(&sk, &[0, 2], &mut rng), encrypt(&sk, &[1, 1], &mut rng)];
let walk = BatchedWalkBackend::new(128);
match eval(&ek, &fs, &cts, &ek.prf(), &walk) {
    Ok(ct) => println!("{:?}", decrypt(&sk, &ct, &sk.prf(), &walk)),
    Err(abort) => println!("bot: {abort}"),   // EventE1 / EventE2 / EventE3
}
```

The white-box hooks used by the test suite (`enc_with_randomness`,
`eval_lincomb`, `shrink_check_e1`, `shrink_slot_pads`, `shrink_walk`,
`unshrink_pads`, `select_by_rank`) are ordinary `pub` functions because
`#[cfg(test)]` items are not visible to integration tests in `tests/`.

## Benchmark CLI

```sh
# Presets: smoke | small | medium | large | all
cargo run --release -- --preset smoke --backend both --trials 3 --csv smoke.csv
cargo run --release -- --preset small --backend batched --trials 2 --csv small.csv

# Custom Cartesian-product sweep (missing lists default to 128 / 1 / 3 / 2 / 2)
cargo run --release -- --lambda 128 --c 1 --q 3,5 --tau 2,5 --t 2,4

# Manual workload (edit manual_workload() in src/bin/bench.rs)
cargo run --release -- --workload manual --backend batched --trials 1
```

| Flag | Default | Meaning |
| --- | --- | --- |
| `--preset` | `smoke` | named preset (conflicts with sweep flags) |
| `--lambda/--c/--q/--tau/--t` | — | comma-separated sweep lists |
| `--backend` | `batched` | `naive`, `batched` or `both` |
| `--batch-size` | `128` | batch size of the batched backend |
| `--trials` | `5` | trials per (config, backend) |
| `--seed` | `1` | master seed; trial `i` of config `k` uses the same seed for every backend |
| `--workload` | `random` | `random` or `manual` |
| `--walk-stats` | off | PRF steps, pads, ns/step, E1/E2/E3 split (Table 3) |
| `--allow-slow-naive` | off | run naive even if `2 t q T > 1e7` |
| `--csv` | — | write one aggregate row per (config, backend) |

**Presets** (`large` / `all` take tens of minutes to hours):

| preset | lambda | c | q | tau | t | B | T |
| --- | --- | --- | --- | --- | --- | --- | --- |
| smoke | 8 | 1 | 3 | 2 | 2 | 27 | 24,192 |
| small | 128 | 1 | 3 | 2 | 2 | 27 | 387,072 |
| medium | 128 | 1 | 3 | 5 | 4 | 54 | 1,520,640 |
| large | 128 | 1 | 5 | 10 | 10 | 275 | 52,992,000 |

### Manual workload

`fn manual_workload() -> (Params, Vec<AffineFunction>, Vec<Vec<u64>>)` in
`src/bin/bench.rs` is one clearly marked literal block that returns the
parameters, the `t` function rows `[c_{j,0}, c_{j,1}, ..., c_{j,tau}]`, and the
`tau` input vectors. Because it returns `Params` itself, no `--q/--tau/--t`
flags need to be kept in sync. Every trial asserts that
`Dec(Eval(Enc(x))) == f(x)`.

### Output

* **stderr:** live per-config / per-trial progress (and abort events).
* **stdout:** Table 1 (runtime breakdown, mean with median below), Table 2
  (sizes and peak heap), a throughput table (output elements/s for Eval, Dec and
  Eval+Dec, plus PRF steps/s with `--walk-stats`), Table 3 (walk stats, only with `--walk-stats`), and
  naive-vs-batched speedups when both ran.
* **CSV columns:**
  * parameters: `lambda, c, q, tau, t, B, T, lambda_T, max_dec_steps, workload, backend, batch_size`
  * trial counts: `trials, completed_trials, aborts`
  * runtimes in ms: `{gen, enc_total, enc_per_ct, eval_lincomb, eval_shrink_e1, eval_shrink_walk, eval_total, dec}_ms_{mean,median}`.
    `eval_*` and `dec` only count completed (non-bot) trials.
  * throughput: `eval_elts_per_s, dec_elts_per_s, eval_dec_elts_per_s`. An *element* is one
    output Z_q slot, so the rate is `t / mean time` over completed trials.
  * sizes: `sk_bytes, ek_bytes, fresh_ct_theoretical_bytes, fresh_ct_theoretical_total_bytes, fresh_ct_in_memory_bytes, compressed_ct_theoretical_bits, compressed_ct_theoretical_bytes, compressed_ct_serialized_bytes, output_plaintext_bits, output_ciphertext_rate`
  * memory: `peak_heap_bytes, peak_heap_delta_bytes`
  * walk stats: `walk_total_prf_evals, walk_prf_evals_per_trial, walk_mean_pad, walk_max_pad, walk_mean_pad_over_t, walk_ns_per_step, walk_steps_per_s, aborts_e1, aborts_e2, aborts_e3, walk_stats_enabled`.
    These are left empty when `--walk-stats` is off.

**Key sizes:** `sk_bytes = 32 + 32 t` (PRF seed plus `t` scalars). `ek_bytes = 32`:
only the PRF seed is counted, because `g` is the fixed Ristretto basepoint and
`B`, `T` derive from `Params`.

**Peak heap:** `CountingAllocator` instruments `alloc`, `alloc_zeroed`,
`realloc` and `dealloc`. Before each (config, backend) block it resets
`PEAK = CURRENT` and records the baseline, so `peak_heap_delta_bytes` covers that
block only.

### Run directories (`--out-dir`)

`--out-dir runs/mt_small` writes a self-contained record of one invocation. The directory must not
exist yet, or must be empty, and this is checked before the benchmark starts.

| file | contents |
|---|---|
| `run.json` | the inputs: exact command line, resolved settings (preset / sweep lists, backend, batch size, trials, seed, parallel mode, threads, chunk size, ...), every parameter set with derived `B`, `T`, `lambda*T`, `max_dec_steps`, the `(mode, threads)` run plan, the manual workload if used, and build / git commit / host info |
| `results.csv` | same rows and columns as `--csv` |
| `report.md` | run settings, parameter sets and every console table as Markdown |
| `tables.txt` | the console tables, verbatim |

```sh
cargo run --release -- --preset small --parallel all --threads 1,4 --trials 2 --out-dir runs/mt_small
```

`/runs/` is git-ignored, as are `*.csv` files written with `--csv`. Keep run directories under
`runs/` so they stay out of commits. A directory written anywhere else is not ignored.

## Verification suite (`tests/correctness.rs`)

1. **White-box invariants:** fresh-ciphertext layout, Eqs. (16)–(17) for `h_0`,
   `h_l`, and Eq. (20) pad shift between the evaluator and decryptor walks.
2. **Reference oracle:** an independent, unoptimized implementation (no MSM,
   batching or bit-packing) must match the intermediate points, compressed
   ciphertexts and outputs on fixed vectors.
3. **Differential & edge cases:**
   * naive and batched backends agree bit for bit for batch sizes
     {1, 2, 3, 7, 16, 128}, with `MockPrf` hits at `0`, `bs-1`, `bs`, `max_b`
     and `max_b+1`;
   * crafted E1/E2/E3 aborts and the Dec error paths;
   * all-zero, maximum-value and constant-term edge cases, and `t = 1` vs `t > 1`;
   * serialization round-trips, and allocator accounting.
4. **Multi-trial:** 500 trials at `(4,1,3,1,1)` with zero mismatches and an
   abort rate below `lambda^-c`. A wrong key never recovers the plaintext.
   The observed abort rate is about 7%, dominated by E2:
   `(1 - 1/T)^(lambda T) ~ e^-4` per walk, over `q` walks.

## Multithreading (`src/parallel.rs`, PLAN_MT.md)

`ExecutionMode` selects how `Enc` / `Eval` / `Dec` run; every mode produces
bit-for-bit identical ciphertexts, outputs and `AbortReason`s.

| mode     | parallelism |
|----------|-------------|
| `none`   | the single-threaded functions in `lhe.rs`, untouched |
| `level1` | Rayon over the `tau` ciphertexts (`enc_batch`), `t+1` lincomb columns, `t` E1 slots and all `t*q` `(slot, mu)` walks of Shrink / Dec |
| `level2` | as `level1` for Enc / lincomb / E1, but every forward walk is searched by **all** workers in `--chunk-size` chunks (`src/walk/parallel_batched.rs`), which removes geometric-tail stragglers. Batched backend only. |

`enc_batch` derives ciphertext `k`'s RNG from `BLAKE3_keyed(master_seed, k)`,
so all modes use the same randomness for a given `--seed` and trial.

```sh
cargo run --release -- --preset smoke --backend batched --parallel all --threads 1,2,4 --trials 2 --csv mt_smoke.csv
cargo run --release -- --preset small --backend batched --parallel all --threads 1,4 --trials 2 --csv mt_small.csv
```

* `--parallel none|level1|level2|all` (default `none`); `none` runs once at 1 thread.
* `--threads 1,2,4,8` (default: all logical cores); `--chunk-size` (default 8192).
* Each run gets its own warmed-up pool, created before the peak-heap reset and
  dropped afterwards.
* The new CSV columns are `parallel_mode`, `threads`, `chunk_size`, `eval_speedup` and
  `dec_speedup`. Speedups are measured against the `none` row of the same
  `(params, backend)`, or else its first 1-thread row.

`tests/multithread.rs` checks:
* cross-mode equivalence over threads {1,2,4,8}, chunk sizes {1,7,64,1024,8192}
  and batch sizes {1,7,128}, aborts included;
* Level 2 hits at chunk boundaries, and an out-of-order multi-hit race;
* double-abort parity;
* `WalkStats` parity;
* concurrent allocator accounting.
