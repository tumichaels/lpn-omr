# Implementation & Benchmarking Plan (v3): Packed ElGamal over $\mathbb{Z}_q$ (Construction C.3)

## 1. Objective & Scope

Implement and benchmark the standalone **Packed ElGamal linearly homomorphic encryption (LHE) scheme over $\mathbb{Z}_q$ with ciphertext compression** from Section 4.2 and Appendix C.3 (**Construction C.3**) of *Somewhat Homomorphic Encryption from Linear Homomorphism and Sparse LPN* (`2024-1760.pdf`).

* **In scope:** `LHE.Gen`, `LHE.Enc`, `LHE.Eval` (including `Shrink`), and `LHE.Dec` (including `Unshrink`); a clean Rust interface for manually specifying affine functions as coefficient arrays; two independent, swappable walk backends (naive vs. batched compression); a four-layer verification suite; and a single-threaded benchmarking CLI outputting runtime, size, and resettable per-configuration peak heap memory to both console tables and CSV.
* **Out of scope:** Sparse-LPN / GSW ciphertexts (Construction 3.2), batch-SHE (Appendix C.4), UnifOMR integration, and multi-threading (though all traits and hot loops must preserve clean seams for a multi-threaded follow-up).

---

## 2. Cryptographic Background & Mathematical Specification

### Core Intuition
The scheme combines three ideas to evaluate $t$ distinct affine functions over $\mathbb{Z}_q$ and compress all $t$ outputs into $t\log_2 q + \lambda_{\text{DDH}}$ bits:
1. **Additive ElGamal over $\mathbb{Z}_p$ simulating $\mathbb{Z}_q$:** Standard exponential ElGamal is additively homomorphic in the exponent modulo the group order $p$, whereas Construction C.3 targets an arbitrarily small plaintext modulus $q$. Given $\tau$ inputs and affine functions $f_j(x_1, \dots, x_\tau) = c_{j,0} + \sum_{k=1}^\tau c_{j,k} x_k$ with inputs and coefficients in $\{0, \dots, q-1\}$, evaluating the lifted function $\hat{f}_j$ over $\mathbb{Z}$ produces an integer strictly less than $B = q^2(\tau + 1)$. Provided $p > B + (q+1)\lambda T$, no wrap-around modulo $p$ occurs, so $h_l = g^{r z_l + \hat{f}_l(\dots)} = g^{r z_l + q \cdot \text{offset}_l + v_l}$ where $v_l = \hat{f}_l(\dots) \bmod q$ and $\text{offset}_l = \lfloor \hat{f}_l(\dots) / q \rfloor \in \{0, \dots, \lfloor B/q \rfloor\}$.
2. **Matrix packing for $t$ distinct affine functions:** Encrypting a vector $\mu = (\mu_1, \dots, \mu_t) \in \mathbb{Z}_q^t$ places $\mu_j$ on the diagonal of a $t \times (t+1)$ matrix of group elements under $t$ secret keys $(z_1, \dots, z_t)$ and $t$ row-wise randomizers $(r_1, \dots, r_t)$. Linearly combining rows across $\tau$ ciphertexts and taking column products collapses all $t$ evaluations into a single $(t+1)$-element vector $(h_0, h_1, \dots, h_t) = (g^r, g^{r z_1 + \hat{f}_1}, \dots, g^{r z_t + \hat{f}_t})$ sharing one common preamble $h_0 = g^r$.
3. **Rank-based distributed discrete log (`Shrink` / `Unshrink`):** To compress $(h_1, \dots, h_t)$ from $t \cdot \lambda_{\text{DDH}}$ bits down to $t \log_2 q$ bits, both the evaluator (starting from $h_l = g^{r z_l + q\cdot \text{offset}_l + v_l}$) and the decryptor (starting from $h'_l = h_0^{z_l} = g^{r z_l}$) walk forward in steps of $g^q$ for each residue class $\mu \in \mathbb{Z}_q$ until a shared PRF outputs `0`. Provided no PRF zero lies in the backward window $h_l \cdot g^{-b}$ for $b \in \{0, \dots, B\}$ ($\neg E_1$), every walk hits a zero within $\lambda T$ steps ($\neg E_2$), and no two distinct residues land within $\pm 1$ steps of each other ($\neg E_3$), the decryptor's stopping distances satisfy $\text{pad}'_{l, (v_l + \mu) \bmod q} = \text{pad}_{l, \mu} + \text{offset}_l + e_{l,\mu}$ with $e_{l,\mu} \in \{0, 1\}$. Shifting all pads by a constant $\text{offset}_l$ plus at most $1$ preserves their strict relative ordering, so the sorted rank $u_l \in \mathbb{Z}_q$ of $\text{pad}_{l,0}$ uniquely recovers $v_l$ on decryption.

### Exact Algorithm Specification (0-Based Rust Indexing)

Use the strict paper formulas verbatim for parameters $(\lambda, c, q, \tau, t)$:
$$B = q^2 \cdot (\tau + 1), \qquad T = 6 \cdot \lambda^c \cdot q^2 \cdot t \cdot (B + 1)$$

Validate on construction of `Params`:
* `lambda >= 1`, `c >= 1`, `q >= 2`, `tau >= 1`, `t >= 1`.
* Compute `B`, `T`, `lambda * T`, `B + (q + 1) * lambda * T`, and `max_dec_steps = lambda * T + (B / q) + 2` using `u128` checked arithmetic (`checked_mul`, `checked_add`, `checked_pow`). Because the Ristretto255 prime order $\ell \approx 2^{252} \gg 2^{128}$, non-overflow of `B + (q + 1) * lambda * T` in `u128` strictly guarantees $\ell > B + (q+1)\lambda T$. Convert step limits passed to `WalkBackend` via `u64::try_from(...)` with a clear error message if exceeded.

The four scheme algorithms proceed as follows:
* **`LHE.Gen(params, rng) -> (SecretKey, EvalKey)`**
  * Sample a 32-byte random PRF key `seed` and $t$ uniform scalars $z_0, \dots, z_{t-1} \leftarrow \mathbb{Z}_\ell$ via `Scalar::random(rng)`.
  * Output `SecretKey { seed, z: Vec<Scalar>, params }` and `EvalKey { seed, b_bound: B, t_param: T, params }` (with fixed Ristretto basepoint $g$).
* **`LHE.Enc(sk, mu: &[u64], rng) -> FreshCiphertext`**
  * Assert `mu.len() == t` and every `mu[j] < q`.
  * Sample $t$ uniform scalars $r_0, \dots, r_{t-1} \leftarrow \mathbb{Z}_\ell$.
  * Build a $t \times (t+1)$ matrix of `RistrettoPoint` values stored row-major as `ct[row][col]` for `row` $j \in 0..t$ and `col` $l \in 0..=t$:
    * Column `l == 0`: $[r_j]g$
    * Column `l >= 1` (`l != j + 1`): $[r_j \cdot z_{l-1}]g$
    * Column `l == j + 1` (diagonal): $[r_j \cdot z_{l-1} + \mu[j]]g$
  * Compute all entries via `RistrettoPoint::mul_base` (precomputed basepoint table).
* **`LHE.Eval(ek, functions: &[AffineFunction], cts: &[FreshCiphertext], prf: &P, walk: &W) -> Result<CompressedCiphertext, AbortReason>`**
  * Assert `functions.len() == t`, `cts.len() == tau`, and all coefficients in `0..q`.
  * **Phase 1 — Homomorphic Linear Combination (`eval_lincomb`):**
    * Import `use curve25519_dalek::traits::VartimeMultiscalarMul;`.
    * For each column $l \in 0..=t$: collect the nonzero `(Scalar::from(functions[j].coeffs[k]), cts[k][j][l])` pairs across all $k \in 0..\tau, j \in 0..t$, and compute $h_l = \sum_{k,j} c_{j,k} \cdot \text{ct}_k[j][l]$ via `RistrettoPoint::vartime_multiscalar_mul` (yielding `RistrettoPoint::identity()` if all coefficients are zero).
    * For $l \ge 1$, add the constant term: $h_l \leftarrow h_l + [c_{l-1, 0}]g$. (For $l = 0$, $c_{0,0} = 0$.)
  * **Phase 2 — `Shrink(ek, h_0, h_1..=h_t)`:**
    * Precompute step points $g_{\text{neg}} = -g$ and $g_q = [q]g$.
    * **Sub-phase 2a — Event $E_1$ check (all slots up front):** For every slot $l \in 1..=t$, check whether $\text{PRF}(h_l + b \cdot (-g)) == 0$ for any $b \in \{0, 1, \dots, B\}$. If any slot hits `0`, return `Err(AbortReason::EventE1)` immediately before running any forward walks. (Checking $E_1$ across all slots up front is mathematically identical to Construction C.3, avoids wasted walks on early aborts, and produces a clean single timer span for `eval_shrink_e1_ms`.)
    * **Sub-phase 2b — Forward walks, $E_2$/$E_3$ checks, and ranking:** For each slot $l \in 1..=t$:
      1. For each $\mu \in \{0, \dots, q-1\}$, starting from $P_{\text{start}} = h_l + [\mu]g$ and stepping by $+g_q$, find the smallest integer $\text{pad}_\mu \in \{0, 1, \dots, \lambda T\}$ such that $\text{PRF}(P_{\text{start}} + \text{pad}_\mu \cdot g_q) == 0$. If none is found in $0..=\lambda T$, return `Err(AbortReason::EventE2)`.
      2. Check all pairs $0 \le \mu < \mu' < q$; if $\vert{}\text{pad}_\mu - \text{pad}_{\mu'}\vert{} \le 1$, return `Err(AbortReason::EventE3)`.
      3. Compute $u_l = \vert{}\{\mu \in 0..q : \text{pad}_\mu < \text{pad}_0\}\vert{} \in \{0, \dots, q-1\}$.
    * Output `CompressedCiphertext { h0: h_0.compress(), ranks: u_1..=u_t }`.
* **`LHE.Dec(sk, ct: &CompressedCiphertext, prf: &P, walk: &W) -> Result<Vec<u64>, DecError>`**
  * Decompress `ct.h0` into a `RistrettoPoint` (returning `Err(DecError::InvalidPoint)` on failure).
  * Precompute $g_q = [q]g$ and `max_dec_steps = lambda * T + (B / q) + 2`.
  * For each slot $l \in 0..t$:
    * Compute $h'_l = [z_l] h_0$.
    * Run **`Unshrink(h'_l, rank = ct.ranks[l])`**: for each $\mu \in \{0, \dots, q-1\}$, starting from $P_{\text{start}} = h'_l + [\mu]g$ and stepping by $+g_q$, find the smallest $\text{pad}'_\mu \in 0..=\text{max\_dec\_steps}$ where $\text{PRF}(P_{\text{start}} + \text{pad}'_\mu \cdot g_q) == 0$ (returning `Err(DecError::ExceededMaxSteps)` if none). Sort pairs `(pad'_\mu, \mu)` ascending by `pad'_\mu` and output the $\mu$ at 0-based index `ct.ranks[l]`.

### Critical Paper Traps & Implementation Gotchas
1. **Figure 3 typo in `LHE.Dec`:** Figure 3 writes `Unshrink(..., h, u_l)` omitting the exponent $z_l$, while Claim C.5 explicitly uses `Unshrink(PRF, seed, g, h_0^{z_l}, u_l)`. **Always compute $h'_l = [z_l] h_0$ before calling `Unshrink`.**
2. **Column-before-row matrix subscripts:** The paper indexes ciphertext entries as $g_{k, l, j}$ (ciphertext $k$, column $l \in \{0,\dots,t\}$, row $j \in [t]$). Use row-major `ct[row][col]` in Rust and verify that row $j$ is scaled by $c_{j,k}$ while column $l$ accumulates into $h_l$.
3. **Zero-inclusive walk bounds:** Pad searches must start at `b = 0` and run through `b = lambda * T` inclusive; Event $E_1$ must test `b = 0` through `b = B` inclusive.
4. **Exact $1/T$ PRF zero-hit probability (do not round $T$ to a power of 2):** Because $T = 6\lambda^c q^2 t (B+1)$ is never a power of 2, rounding up to $2^{\lceil \log_2 T \rceil}$ can nearly double walk runtime. Hash the 32-byte compressed point with keyed BLAKE3, read bytes `0..16` as little-endian `u128`, and treat it as a zero hit iff `(val % (T as u128)) == 0` (modulo bias $< 2^{-64}$).

---

## 3. Concrete Instantiation, Pinned Crates & Architecture

### Pinned Dependencies (`Cargo.toml`)
Pin exact compatible major versions to prevent `rand_core` and MSRV mismatches:
```toml
[dependencies]
curve25519-dalek = { version = "4", features = ["alloc", "rand_core", "precomputed-tables"] }
blake3 = "1"
rand = "0.8"
rand_chacha = "0.3"
clap = { version = "4", features = ["derive"] }
csv = "1"
comfy-table = "7"
```

### Pluggable PRF Trait (`PrfOracle`)
Define a zero-cost static-dispatch trait so production runs use zero-allocation keyed BLAKE3 while tests can inject synthetic hits at exact indices:

```rust
pub trait PrfOracle: Sync {
    fn is_zero(&self, point_bytes: &[u8; 32]) -> bool;
}
```
* **`Blake3Prf`:** Holds `seed: [u8; 32]` and `t_param: u128`. Evaluates `blake3::keyed_hash(&self.seed, point_bytes)`, converts bytes `0..16` via `u128::from_le_bytes`, and returns `(val % self.t_param) == 0`.
* **`MockPrf` (`#[cfg(test)]`):** Matches a pre-configured `HashSet<[u8; 32]>` of compressed points for deterministic boundary and abort testing.

### Modular Walk Backends (`WalkBackend` Trait)
Isolate each walk strategy in its own standalone file under `src/walk/` so either backend can be toggled via CLI/generics or deleted cleanly:

```rust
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
}
```

1. **`NaiveWalkBackend` (`src/walk/naive.rs`):**
   * Loops `b` from `0..=max_b`, calls `curr.compress().to_bytes()`, checks `prf.is_zero(&bytes)`, and advances `curr += step`.
2. **`BatchedWalkBackend` (`src/walk/batched.rs`):**
   * Stores `batch_size: usize` (assert `batch_size >= 1`, default `128`, CLI-configurable) and precomputed `inv2 = Scalar::from(2u64).invert()`.
   * Uses `RistrettoPoint::double_and_compress_batch`, which batches the field inverse square root across a slice of points to compute $\text{enc}([2]P_i)$.
   * **Exact halving equivalence:** Before a walk, compute `curr = start * self.inv2` and `half_step = step * self.inv2`. Since $\ell$ is an odd prime, $[2]([2^{-1}](\text{start} + b \cdot \text{step})) = \text{start} + b \cdot \text{step}$ identically in $\mathbb{G}$, guaranteeing **bit-for-bit identical** point encodings, PRF hits, pad values, and abort outcomes to `NaiveWalkBackend`.
   * **Mandatory batch clamping:** Reuse a single preallocated `buf: Vec<RistrettoPoint>` per walk. On each iteration starting at index `b`, compute `remaining = (max_b - b).saturating_add(1)` and `chunk_len = (remaining.min(self.batch_size as u64)) as usize`. Populate **only** `buf[..chunk_len]` and pass `&buf[..chunk_len]` to `double_and_compress_batch` so the walk can **never** evaluate `b > max_b` or trigger spurious hits past the bound.
   * *Allocation note:* `double_and_compress_batch` internally allocates a temporary `Vec<CompressedRistretto>` of `32 * chunk_len` bytes (4 KB at `batch_size = 128`) per batch, which is immediately dropped each iteration and does not bloat peak heap.

### Concrete Ciphertext Serialization & Key Sizes
* **`CompressedCiphertext::to_bytes(&self, q: u64) -> Vec<u8>` and `from_bytes(bytes: &[u8], q: u64, t: usize) -> Result<Self, SerError>`:**
  * First 32 bytes: `self.h0.to_bytes()`.
  * Remaining bytes: pack all $t$ ranks consecutively using fixed-width `bits_per_rank = (u64::BITS - (q - 1).leading_zeros()) as usize` bits per rank (LSB-first), zero-padding the final byte. Serialized size is `32 + (t * bits_per_rank).div_ceil(8)` bytes.
* **Key byte sizes (canonical wire representation):**
  * `sk_bytes = 32 + 32 * t` (32-byte PRF `seed` + $t$ 32-byte scalars).
  * `ek_bytes = 32` (32-byte PRF `seed`, since $g$ is the fixed Ristretto basepoint and $B, T$ are derived from `Params`; document this explicitly in README/output).

### Resettable Per-Configuration Peak Heap Tracking
Install a `CountingAllocator` in `src/alloc_stats.rs` wrapping `std::alloc::System` as `#[global_allocator]` **only in `src/bin/bench.rs`** (not `lib.rs`), avoiding the lifetime high-water-mark limitation of `getrusage(RUSAGE_SELF).ru_maxrss` across multi-config sweeps.
* Track `CURRENT_BYTES` and `PEAK_BYTES` with `AtomicUsize` (relaxed ordering, updating `PEAK_BYTES` via `fetch_max` after every net increase).
* **Instrument all four `GlobalAlloc` methods** (never leave `alloc_zeroed` or `realloc` uninstrumented, or `Vec` growth will underflow `CURRENT_BYTES`):
  * `alloc`: call `System.alloc(layout)`; if non-null, add `layout.size()` and update peak.
  * `alloc_zeroed`: call `System.alloc_zeroed(layout)`; if non-null, add `layout.size()` and update peak.
  * `dealloc`: call `System.dealloc(ptr, layout)` and subtract `layout.size()`.
  * `realloc`: call `System.realloc(ptr, layout, new_size)`; if non-null, add `new_size - layout.size()` and update peak when `new_size >= layout.size()`, or subtract `layout.size() - new_size` when `new_size < layout.size()`.
* Before each `(config, backend)` benchmark block, call `reset_peak()` (`PEAK = CURRENT`) and record `baseline = CURRENT`. Report both `peak_heap_bytes` and `peak_heap_delta_bytes = peak.saturating_sub(baseline)`.

### Seams for the Multi-Threaded Follow-Up
* Keep `WalkBackend` and `PrfOracle` stateless (`&self`) and `Send + Sync`.
* Keep column loops ($l \in 0..=t$ in `eval_lincomb`) and slot loops ($l \in 1..=t$ in `Shrink` and `LHE.Dec`, plus $\mu \in 0..q$ inside each slot) operating over independent outputs so migrating `.iter()` to Rayon's `.par_iter()` requires no structural refactoring.

---

## 4. Repository Layout & User Interfaces

```text
elgamal-packing-bench/
├── Cargo.toml
├── README.md                 # Build, run, sweep, manual-workload, and CSV documentation
├── src/
│   ├── lib.rs
│   ├── params.rs             # Params { lambda, c, q, tau, t }, strict B & T, checked u128 math, presets
│   ├── prf.rs                # PrfOracle trait + Blake3Prf (exact 1/T zero test)
│   ├── affine.rs             # AffineFunction struct, manual coefficient-array builders, plain/lifted eval
│   ├── walk/
│   │   ├── mod.rs            # WalkBackend trait + optional WalkStats
│   │   ├── naive.rs          # NaiveWalkBackend (standalone, removable)
│   │   └── batched.rs        # BatchedWalkBackend (standalone, removable)
│   ├── lhe.rs                # SecretKey, EvalKey, FreshCiphertext, CompressedCiphertext, Gen/Enc/Eval/Dec
│   ├── metrics.rs            # Timings, theoretical & serialized sizes, table/CSV formatters
│   ├── alloc_stats.rs        # Resettable CountingAllocator (all 4 GlobalAlloc methods)
│   └── bin/
│       └── bench.rs          # CLI runner for presets, custom sweeps, and manual workloads
└── tests/
    └── correctness.rs        # 4-layer verification suite + allocator & serialization tests
```

### Interface for Manually Specifying Affine Functions
Provide direct array constructors in `src/affine.rs`:

```rust
/// Represents f(x_0, ..., x_{tau-1}) = c0 + sum_{k=0..tau} coeffs[k] * x_k (mod q)
#[derive(Clone, Debug)]
pub struct AffineFunction {
    pub c0: u64,
    pub coeffs: Vec<u64>, // length tau, each in 0..q
}

impl AffineFunction {
    /// Construct from `[c0, c1, ..., c_tau]`, asserting length == tau + 1 and all entries < q.
    pub fn from_slice(all_coeffs: &[u64], q: u64, tau: usize) -> Self { ... }

    /// Specify all `t` functions from a 2D array:
    /// `&[&[c_{0,0}, c_{0,1}, ..., c_{0,tau}], ..., &[c_{t-1,0}, ...]]`
    pub fn batch_from_arrays(rows: &[&[u64]], q: u64, tau: usize, t: usize) -> Vec<Self> { ... }

    /// Plaintext evaluation mod q and lifted integer evaluation for white-box tests.
    pub fn eval_plain(&self, xs: &[u64], q: u64) -> u64 { ... }
    pub fn eval_lifted(&self, xs: &[u64]) -> u128 { ... }
}
```

In `src/bin/bench.rs`, expose a clearly marked `fn manual_workload() -> (Params, Vec<AffineFunction>, Vec<Vec<u64>>)` hook invoked via `--workload manual`. Returning `Params` directly from `manual_workload()` lets the user edit one literal array block in `bench.rs` and run immediately without manually syncing `--q/--tau/--t` CLI flags.

---

## 5. Benchmarking Plan: Presets, Safety Guards, Metrics & Outputs

### Parameter Presets & Sweep Support
All presets strictly compute $B = q^2(\tau + 1)$ and $T = 6\lambda^c q^2 t (B+1)$:

| Preset | $\lambda$ | $c$ | $q$ | $\tau$ | $t$ | $B$ | $T$ | Expected walk steps (`Shrink` $\approx$ `Dec`) | Purpose |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`smoke`** | 8 | 1 | 3 | 2 | 2 | 27 | 24,192 | $\sim 1.45 \times 10^5$ | Fast verification (<1 s) |
| **`small`** | 128 | 1 | 3 | 2 | 2 | 27 | 387,072 | $\sim 2.32 \times 10^6$ | Baseline 128-bit benchmark |
| **`medium`** | 128 | 1 | 3 | 5 | 4 | 54 | 1,520,640 | $\sim 1.82 \times 10^7$ | Mid-scale benchmark |
| **`large`** | 128 | 1 | 5 | 10 | 10 | 275 | 52,992,000 | $\sim 2.65 \times 10^9$ | Large stress benchmark |

* **CLI flags & custom sweeps:**
  * `--preset <smoke|small|medium|large|all>` **or** comma-separated sweep lists (`--lambda 128 --c 1 --q 3,5 --tau 2,5 --t 2,4`, Cartesian product).
  * `--backend <naive|batched|both>` (default `batched`), `--batch-size <usize>` (default `128`), `--trials <usize>`, `--seed <u64>`, `--workload <random|manual>` (default `random`), `--walk-stats` (default `false`), `--allow-slow-naive` (default `false`), `--csv <path>`.
* **Safety guards:**
  * **Debug-build warning:** If `cfg!(debug_assertions)` is true, print a prominent warning to `stderr` recommending `cargo run --release`.
  * **Naive slow-run guard:** If `naive` is selected for a configuration where expected total walk steps $2 \cdot t \cdot q \cdot T > 10^7$, log a clear warning to `stderr` and skip `naive` for that config unless `--allow-slow-naive` is passed.

### Required Metrics

1. **Runtime Breakdown (Primary)** — measured per trial via `std::time::Instant`, reporting mean and median in milliseconds (formatted cleanly in ms/s for console):
   * `gen_ms`: `LHE.Gen`
   * `enc_total_ms` and `enc_per_ct_ms`: `LHE.Enc` across all $\tau$ input ciphertexts
   * `eval_lincomb_ms`: `LHE.Eval` Phase 1 (MSM + constant term)
   * `eval_shrink_e1_ms`: `Shrink` Event $E_1$ backward check across all $t$ slots ($b \in 0..=B$)
   * `eval_shrink_walk_ms`: `Shrink` pad search + $E_2$/$E_3$ checks + ranking
   * `eval_total_ms`: total `LHE.Eval`
   * `dec_ms`: `LHE.Dec` (`h0^{z_l}` + `Unshrink`)
   * *Abort handling:* Always assert `Dec(Eval(Enc(x))) == plain_eval(x)` on every non-$\bot$ trial. Record `completed_trials` and `aborts` in every output row, and **exclude aborted trials from all `eval_*` and `dec_ms` averages** so early aborts cannot skew runtimes downward.

2. **Size & Memory (Primary)** — both theoretical bit-packed sizes (per Lemma 4.4) and concrete Rust/serialized sizes:
   * `sk_bytes` ($32 + 32t$) and `ek_bytes` ($32$)
   * `fresh_ct_theoretical_bytes`: $32 \cdot t(t+1)$ bytes per ciphertext (and total across $\tau$ ciphertexts)
   * `fresh_ct_in_memory_bytes`: `size_of::<RistrettoPoint>() * t * (t + 1)`
   * `compressed_ct_theoretical_bits` / `bytes`: $256 + t \log_2 q$ bits and $\lceil (256 + t \log_2 q)/8 \rceil$ bytes
   * `compressed_ct_serialized_bytes`: `ct.to_bytes(q).len()` ($32 + \lceil t \lceil \log_2 q \rceil / 8 \rceil$ bytes)
   * `output_plaintext_bits`: $t \log_2 q$ bits
   * `output_ciphertext_rate`: $(256 + t \log_2 q) / (t \log_2 q)$
   * `peak_heap_bytes` and `peak_heap_delta_bytes`: per-configuration resettable peak heap via `CountingAllocator`.

3. **Walk Statistics (Optional — OFF by Default)**
   * Disabled by default (`stats: Option<&mut WalkStats>` passed as `None`) for zero hot-loop counter overhead.
   * When `--walk-stats` is passed, additionally record total PRF steps, mean/max $\text{pad}_{l,\mu}$ vs. $T$, average ns/step, and abort counts split by `E1` / `E2` / `E3`.

### Output Format
* **Console:** Aligned tables via `comfy-table` — Table 1 for Runtime Breakdown, Table 2 for Size & Memory (plus Table 3 for Walk Stats only when `--walk-stats` is enabled). Flush live per-config/per-trial progress to `stderr`.
* **CSV:** One row per `(params, backend)` aggregate containing all parameter, `completed_trials`, `aborts`, runtime, and size/memory columns (plus walk-stat columns when `--walk-stats` is enabled, left empty otherwise).

---

## 6. Four-Layer Verification & Acceptance Criteria

All tests must pass under `cargo test --release`:

1. **Layer 1 — White-Box Algebraic Invariants (Prevents Silent Self-Consistent Bugs):**
   Expose `#[cfg(test)]` hooks (`enc_with_randomness`, `eval_lincomb`, and raw `Shrink`/`Unshrink` pad arrays) and assert directly:
   * **Ciphertext layout:** Every entry `ct[j][l]` equals $[r_j \cdot z_l + \mu_j \cdot \mathbb{I}_{l == j+1}]g$ (with $z_0 = 1$).
   * **Equations (16)–(17):** Before `Shrink`, compute $r = \sum_{k,j} c_{j,k} r_{k,j} \bmod \ell$ and $\hat{f}_l = c_{l,0} + \sum_k c_{l,k} x_l^{(k)} \in \mathbb{Z}$ in plaintext and assert $h_0 == [r]g$ and $h_l == [r z_l + \hat{f}_l]g$ for all $l \in 1..=t$.
   * **Equation (20):** On every non-$\bot$ run, every slot $l$, and every $\mu \in \mathbb{Z}_q$, assert the decryptor's pads satisfy $\text{pad}'_{l, (v_l + \mu) \bmod q} == \text{pad}_{l, \mu} + \lfloor \hat{f}_l / q \rfloor + \mathbb{I}_{v_l + \mu \ge q}$.
2. **Layer 2 — Independent Minimal Reference Oracle:**
   Include a standalone ~50-line unoptimized reference implementation inside `tests/correctness.rs` (naive scalar loops, no MSM, no batching, no bit-packing) and assert identical intermediate $h_l$ points, compressed ciphertexts, and decrypted outputs against the library on fixed deterministic vectors.
3. **Layer 3 — Differential Equivalence, Batch Boundaries, Serialization & Allocator:**
   * **Bit-for-bit backend equivalence:** Across batch sizes `{1, 2, 3, 7, 16, 128}`, assert `NaiveWalkBackend` and `BatchedWalkBackend` produce identical results on both random `smoke` instances and synthetic `MockPrf` tests with hits placed at exact boundary indices: `b = 0`, `b = batch_size - 1`, `b = batch_size`, `b = max_b`, and `b = max_b + 1` (confirming `max_b + 1` is **not** hit).
   * **Deterministic abort detection:** Using `MockPrf`, verify `Shrink` returns `EventE1`, `EventE2`, and `EventE3` under crafted hit positions, and `Dec` returns `ExceededMaxSteps` when no hit exists.
   * **Cryptographic edge cases:** All-zero inputs and all-zero affine functions ($h_0 = \text{identity}$), maximum inputs ($\mu_j = q-1$) with maximum coefficients ($c_{j,k} = q-1$, verifying $\hat{f}_l < B$), nonzero constant terms $c_{j,0}$, and $t = 1$ vs. $t > 1$.
   * **Serialization & allocator tests:** Verify `CompressedCiphertext::to_bytes` / `from_bytes` round-trips across $q \in \{2, 3, 4, 5, 7, 16, 257\}$ and $t \in \{1, 2, 7, 8, 9, 17\}$. Verify `CountingAllocator` tracks `alloc`, `alloc_zeroed`, `realloc` (growing and shrinking `Vec`s), and `dealloc` without underflow or drift.
4. **Layer 4 — Multi-Trial Correctness & Wrong-Key Sanity:**
   * Run 500 randomized trials at $(\lambda = 4, c = 1, q = 3, \tau = 1, t = 1)$ ($B = 18, T = 4104$; finishes in a few seconds with `BatchedWalkBackend` in release mode). Assert **zero** silent decryption mismatches across all non-$\bot$ trials and verify empirical abort rate stays well within the theoretical bound $\lambda^{-c} = 0.25$ (expected actual abort rate is $\sim 0.6\%$, i.e., a handful of aborts).
   * Verify that decrypting with a freshly sampled wrong secret key $z'$ fails to recover the true plaintext vector on multi-slot ciphertexts.
5. **CLI Smoke Validation:**
   * Run `cargo run --release -- --preset smoke --backend both --trials 3 --csv smoke.csv`, `cargo run --release -- --preset small --backend batched --trials 2 --csv small.csv`, and `cargo run --release -- --workload manual --backend batched --trials 1`.
   * Confirm `BatchedWalkBackend` is markedly faster than `NaiveWalkBackend`, `peak_heap_delta_bytes` resets cleanly across presets in a sweep, console tables render cleanly, and CSV files parse cleanly.
