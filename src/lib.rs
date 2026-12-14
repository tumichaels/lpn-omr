//! Packed ElGamal linearly homomorphic encryption over `Z_q` with ciphertext
//! compression (Construction C.3 of *Somewhat Homomorphic Encryption from
//! Linear Homomorphism and Sparse LPN*, ePrint 2024/1760).
//!
//! * [`params`] — `Params { lambda, c, q, tau, t }`, strict `B` and `T`.
//! * [`prf`] — `PrfOracle` trait and keyed-BLAKE3 `Blake3Prf`.
//! * [`affine`] — manual affine-function builders.
//! * [`walk`] — `WalkBackend` trait with naive and batched backends.
//! * [`lhe`] — `keygen` / `encrypt` / `eval` (+ `Shrink`) / `decrypt` (+ `Unshrink`).
//! * [`parallel`] — `ExecutionMode` (`None` / `Level1` / `Level2`) and Rayon-parallel Eval / Dec.
//! * [`metrics`] — timing aggregation, size reports, tables and CSV.
//! * [`report`] — `--out-dir` run directories (run.json, results.csv, report.md, tables.txt).
//! * [`alloc_stats`] — resettable peak-heap `CountingAllocator`.

pub mod affine;
pub mod alloc_stats;
pub mod lhe;
pub mod metrics;
pub mod parallel;
pub mod params;
pub mod prf;
pub mod report;
pub mod walk;

pub use affine::AffineFunction;
pub use lhe::{
    AbortReason, CompressedCiphertext, DecError, EvalKey, EvalPoints, FreshCiphertext, SecretKey,
    SerError, decrypt, encrypt, eval, keygen,
};
pub use parallel::ExecutionMode;
pub use params::{ParamError, Params};
pub use prf::{Blake3Prf, PrfOracle};
pub use walk::{BatchedWalkBackend, NaiveWalkBackend, WalkBackend, WalkStats};
