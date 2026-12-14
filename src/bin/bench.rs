//! Benchmark CLI for Construction C.3 (single-threaded baseline plus the
//! Rayon `level1` / `level2` execution modes of PLAN_MT.md).
//!
//! ```text
//! cargo run --release -- --preset smoke --backend both --trials 3 --csv smoke.csv
//! cargo run --release -- --preset small --parallel all --threads 1,4 --trials 2 --csv mt_small.csv
//! cargo run --release -- --lambda 128 --c 1 --q 3,5 --tau 2,5 --t 2,4
//! cargo run --release -- --workload manual --backend batched --trials 1
//! ```

use std::io::Write;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use clap::{Parser, ValueEnum};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha20Rng;

use lpn_omr::alloc_stats::CountingAllocator;
use lpn_omr::lhe::{self, AbortReason, CompressedCiphertext};
use lpn_omr::metrics::{
    self, ConfigResult, RuntimeReport, SizeReport, TrialSamples, WalkStatsReport, elts_per_s,
    fmt_ms, fmt_rate,
};
use lpn_omr::parallel::{self, ExecutionMode};
use lpn_omr::params::PRESET_NAMES;
use lpn_omr::report::{self, Json};
use lpn_omr::walk::batched::DEFAULT_BATCH_SIZE;
use lpn_omr::walk::parallel_batched::DEFAULT_CHUNK_SIZE;
use lpn_omr::{AffineFunction, BatchedWalkBackend, NaiveWalkBackend, Params, WalkBackend, WalkStats};

#[global_allocator]
static ALLOC: CountingAllocator = CountingAllocator::new();

/// Naive is skipped above this many expected walk steps (`2 t q T`) unless
/// `--allow-slow-naive` is given.
const NAIVE_STEP_LIMIT: u128 = 10_000_000;

// ============================================================================
// MANUAL WORKLOAD — edit this block, then run with `--workload manual`.
//
// Semantics: there are `tau` input plaintext vectors x^(0..tau), each with `t`
// slots in Z_q, and `t` affine functions f_0..f_{t-1}. Output slot j is
//     f_j(x^(0)_j, x^(1)_j, ..., x^(tau-1)_j) = c_{j,0} + sum_k c_{j,k} x^(k)_j  (mod q).
// Each function row is [c_{j,0}, c_{j,1}, ..., c_{j,tau}].
// ============================================================================
fn manual_workload() -> (Params, Vec<AffineFunction>, Vec<Vec<u64>>) {
    // (lambda, c, q, tau, t)
    let params = Params::new(8, 1, 3, 3, 2).expect("valid manual parameters");

    // t = 2 functions, each [c0, c1, c2, c3] for tau = 3 inputs.
    let functions = AffineFunction::batch_from_arrays(
        &[
            &[1, 2, 0, 1], // f_0 = 1 + 2 x0 + 0 x1 + 1 x2
            &[0, 1, 1, 1], // f_1 = 0 + 1 x0 + 1 x1 + 1 x2
        ],
        params.q,
        params.tau,
        params.t,
    );

    // tau = 3 input vectors, each with t = 2 slots.
    let inputs = vec![
        vec![2, 1], // x^(0)
        vec![1, 2], // x^(1)
        vec![0, 2], // x^(2)
    ];

    (params, functions, inputs)
}
// ============================================================================

#[derive(Copy, Clone, Debug, PartialEq, Eq, ValueEnum)]
enum BackendChoice {
    Naive,
    Batched,
    Both,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, ValueEnum)]
enum ParallelChoice {
    None,
    Level1,
    Level2,
    All,
}

/// One execution mode of a sweep, before its pool is built.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum ModeKind {
    None,
    Level1,
    Level2,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, ValueEnum)]
enum WorkloadChoice {
    Random,
    Manual,
}

#[derive(Parser, Debug)]
#[command(
    name = "bench",
    about = "Benchmark Packed ElGamal LHE over Z_q with compression (Construction C.3)"
)]
struct Cli {
    /// Parameter preset: smoke | small | medium | large | all.
    #[arg(long, conflicts_with_all = ["lambda", "c", "q", "tau", "t"])]
    preset: Option<String>,
    /// Sweep list for lambda (comma-separated; default 128 in sweep mode).
    #[arg(long, value_delimiter = ',')]
    lambda: Vec<u64>,
    /// Sweep list for c (default 1 in sweep mode).
    #[arg(long, value_delimiter = ',')]
    c: Vec<u32>,
    /// Sweep list for q (default 3 in sweep mode).
    #[arg(long, value_delimiter = ',')]
    q: Vec<u64>,
    /// Sweep list for tau (default 2 in sweep mode).
    #[arg(long, value_delimiter = ',')]
    tau: Vec<usize>,
    /// Sweep list for t (default 2 in sweep mode).
    #[arg(long, value_delimiter = ',')]
    t: Vec<usize>,
    /// Walk backend(s) to benchmark.
    #[arg(long, value_enum, default_value_t = BackendChoice::Batched)]
    backend: BackendChoice,
    /// Batch size for the batched backend.
    #[arg(long, default_value_t = DEFAULT_BATCH_SIZE)]
    batch_size: usize,
    /// Trials per (config, backend).
    #[arg(long, default_value_t = 5)]
    trials: usize,
    /// Master RNG seed (each trial derives its own deterministic seed).
    #[arg(long, default_value_t = 1)]
    seed: u64,
    /// Random functions/inputs, or the hard-coded `manual_workload()` block.
    #[arg(long, value_enum, default_value_t = WorkloadChoice::Random)]
    workload: WorkloadChoice,
    /// Collect walk statistics (PRF steps, pads, ns/step, abort split).
    #[arg(long)]
    walk_stats: bool,
    /// Run the naive backend even when 2 t q T > 1e7 steps.
    #[arg(long)]
    allow_slow_naive: bool,
    /// Execution mode(s): none (single-threaded), level1 (cross-walk),
    /// level2 (intra-walk chunks) or all.
    #[arg(long, value_enum, default_value_t = ParallelChoice::None)]
    parallel: ParallelChoice,
    /// Thread counts for level1 / level2 (comma-separated; default: all
    /// logical cores). `none` always runs once, at 1 thread.
    #[arg(long, value_delimiter = ',')]
    threads: Vec<usize>,
    /// Steps per claimed chunk in level2.
    #[arg(long, default_value_t = DEFAULT_CHUNK_SIZE)]
    chunk_size: u64,
    /// Write a run directory: run.json (inputs), results.csv, report.md and
    /// tables.txt. Must not exist yet, or be empty.
    #[arg(long)]
    out_dir: Option<PathBuf>,
    /// Write aggregate rows to this CSV file.
    #[arg(long)]
    csv: Option<PathBuf>,
}

enum Workload {
    Random,
    Manual {
        functions: Vec<AffineFunction>,
        inputs: Vec<Vec<u64>>,
    },
}

impl Workload {
    fn name(&self) -> &'static str {
        match self {
            Workload::Random => "random",
            Workload::Manual { .. } => "manual",
        }
    }
}

fn build_configs(cli: &Cli) -> Result<(Vec<Params>, Workload), String> {
    if cli.workload == WorkloadChoice::Manual {
        if cli.preset.is_some() || !(cli.lambda.is_empty() && cli.c.is_empty() && cli.q.is_empty() && cli.tau.is_empty() && cli.t.is_empty()) {
            eprintln!("note: --workload manual takes its parameters from manual_workload(); ignoring --preset / sweep flags");
        }
        let (p, functions, inputs) = manual_workload();
        assert_eq!(inputs.len(), p.tau, "manual_workload: need tau input vectors");
        for x in &inputs {
            assert_eq!(x.len(), p.t, "manual_workload: each input needs t slots");
            assert!(x.iter().all(|&v| v < p.q), "manual_workload: inputs must be < q");
        }
        return Ok((vec![p], Workload::Manual { functions, inputs }));
    }
    let sweep = !(cli.lambda.is_empty() && cli.c.is_empty() && cli.q.is_empty() && cli.tau.is_empty() && cli.t.is_empty());
    if sweep {
        let or = |v: &Vec<u64>, d: u64| if v.is_empty() { vec![d] } else { v.clone() };
        let lambdas = or(&cli.lambda, 128);
        let cs = if cli.c.is_empty() { vec![1] } else { cli.c.clone() };
        let qs = or(&cli.q, 3);
        let taus = if cli.tau.is_empty() { vec![2] } else { cli.tau.clone() };
        let ts = if cli.t.is_empty() { vec![2] } else { cli.t.clone() };
        let mut out = Vec::new();
        for &l in &lambdas {
            for &c in &cs {
                for &q in &qs {
                    for &tau in &taus {
                        for &t in &ts {
                            out.push(Params::new(l, c, q, tau, t).map_err(|e| e.to_string())?);
                        }
                    }
                }
            }
        }
        return Ok((out, Workload::Random));
    }
    let name = cli.preset.as_deref().unwrap_or("smoke");
    let names: Vec<&str> = if name == "all" { PRESET_NAMES.to_vec() } else { vec![name] };
    let configs = names
        .iter()
        .map(|n| {
            Params::preset(n).ok_or_else(|| format!("unknown preset '{n}' (expected smoke|small|medium|large|all)"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok((configs, Workload::Random))
}

/// `(mode, threads)` runs in order. `none` runs exactly once at 1 thread,
/// never repeated across the `--threads` sweep.
fn mode_plan(cli: &Cli) -> Vec<(ModeKind, usize)> {
    let threads = if cli.threads.is_empty() {
        vec![std::thread::available_parallelism().map_or(1, |n| n.get())]
    } else {
        let mut v = Vec::new();
        for &n in &cli.threads {
            if !v.contains(&n) {
                v.push(n);
            }
        }
        v
    };
    let kinds: &[ModeKind] = match cli.parallel {
        ParallelChoice::None => &[ModeKind::None],
        ParallelChoice::Level1 => &[ModeKind::Level1],
        ParallelChoice::Level2 => &[ModeKind::Level2],
        ParallelChoice::All => &[ModeKind::None, ModeKind::Level1, ModeKind::Level2],
    };
    let mut plan = Vec::new();
    for &k in kinds {
        if k == ModeKind::None {
            plan.push((k, 1));
        } else {
            plan.extend(threads.iter().map(|&n| (k, n)));
        }
    }
    plan
}

/// Build (and warm up) a dedicated pool for one run, so pool allocations sit
/// before the run's `reset_peak`; the pool is dropped before the next one.
fn with_mode(kind: ModeKind, threads: usize, chunk_size: u64, f: impl FnOnce(&ExecutionMode<'_>)) {
    if kind == ModeKind::None {
        return f(&ExecutionMode::None);
    }
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .expect("build Rayon thread pool");
    pool.broadcast(|_| {});
    let exec = match kind {
        ModeKind::Level1 => ExecutionMode::Level1 { pool: &pool },
        _ => ExecutionMode::Level2 { pool: &pool, chunk_size },
    };
    f(&exec);
    drop(pool);
}

/// The command line as typed (shell-quoted where needed).
fn command_line() -> String {
    std::env::args()
        .map(|a| {
            if !a.is_empty() && a.chars().all(|c| c.is_ascii_alphanumeric() || "-_=.,/:".contains(c)) {
                a
            } else {
                format!("'{}'", a.replace('\'', r"'\''"))
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// `run.json` contents and the `(setting, value)` rows of `report.md`.
fn run_info(
    cli: &Cli,
    configs: &[Params],
    workload: &Workload,
    modes: &[(ModeKind, usize)],
    started: u64,
) -> (Json, Vec<(String, String)>) {
    let enum_name = |v: &dyn std::fmt::Debug| format!("{v:?}").to_lowercase();
    let list = |v: &[String]| if v.is_empty() { "-".to_string() } else { v.join(",") };
    let strs = |v: &[u64]| v.iter().map(|x| x.to_string()).collect::<Vec<_>>();
    let mode_name = |k: ModeKind| enum_name(&k);
    let threads: Vec<usize> = {
        let mut v: Vec<usize> = Vec::new();
        for &(_, n) in modes {
            if !v.contains(&n) {
                v.push(n);
            }
        }
        v
    };
    let preset = match (&cli.preset, cli.workload, configs.len()) {
        (_, WorkloadChoice::Manual, _) => None,
        (Some(p), _, _) => Some(p.clone()),
        (None, _, _) if cli.lambda.is_empty() && cli.c.is_empty() && cli.q.is_empty() && cli.tau.is_empty() && cli.t.is_empty() => {
            Some("smoke".into())
        }
        _ => None,
    };
    let settings: Vec<(&str, String)> = vec![
        ("preset", preset.clone().unwrap_or_else(|| "-".into())),
        ("sweep lambda", list(&strs(&cli.lambda))),
        ("sweep c", list(&cli.c.iter().map(|x| x.to_string()).collect::<Vec<_>>())),
        ("sweep q", list(&strs(&cli.q))),
        ("sweep tau", list(&cli.tau.iter().map(|x| x.to_string()).collect::<Vec<_>>())),
        ("sweep t", list(&cli.t.iter().map(|x| x.to_string()).collect::<Vec<_>>())),
        ("workload", workload.name().into()),
        ("backend", enum_name(&cli.backend)),
        ("batch_size", cli.batch_size.to_string()),
        ("trials", cli.trials.to_string()),
        ("seed", cli.seed.to_string()),
        ("parallel", enum_name(&cli.parallel)),
        ("threads", threads.iter().map(|n| n.to_string()).collect::<Vec<_>>().join(",")),
        ("chunk_size", cli.chunk_size.to_string()),
        ("walk_stats", cli.walk_stats.to_string()),
        ("allow_slow_naive", cli.allow_slow_naive.to_string()),
        ("csv", cli.csv.as_ref().map_or("-".into(), |p| p.display().to_string())),
    ];
    let (commit, dirty) = report::git_state();
    let build = if cfg!(debug_assertions) { "debug" } else { "release" };
    let host_threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let manual = match workload {
        Workload::Random => Json::Null,
        Workload::Manual { functions, inputs } => Json::obj(vec![
            (
                "functions",
                Json::Arr(
                    functions
                        .iter()
                        .map(|f| Json::obj(vec![("c0", Json::num(f.c0)), ("coeffs", Json::Arr(f.coeffs.iter().map(Json::num).collect()))]))
                        .collect(),
                ),
            ),
            ("inputs", Json::Arr(inputs.iter().map(|x| Json::Arr(x.iter().map(Json::num).collect())).collect())),
        ]),
    };
    let nums = |v: &[u64]| Json::Arr(v.iter().map(Json::num).collect());
    let json = Json::obj(vec![
        ("tool", Json::str("lpn-omr bench")),
        ("crate_version", Json::str(env!("CARGO_PKG_VERSION"))),
        ("created_utc", Json::str(report::iso8601_utc(started))),
        ("unix_time", Json::num(started)),
        ("command_line", Json::Arr(std::env::args().map(Json::str).collect())),
        (
            "settings",
            Json::obj(vec![
                ("preset", Json::opt(preset, Json::str)),
                ("sweep_lambda", nums(&cli.lambda)),
                ("sweep_c", Json::Arr(cli.c.iter().map(Json::num).collect())),
                ("sweep_q", nums(&cli.q)),
                ("sweep_tau", Json::Arr(cli.tau.iter().map(Json::num).collect())),
                ("sweep_t", Json::Arr(cli.t.iter().map(Json::num).collect())),
                ("workload", Json::str(workload.name())),
                ("backend", Json::str(enum_name(&cli.backend))),
                ("batch_size", Json::num(cli.batch_size)),
                ("trials", Json::num(cli.trials)),
                ("seed", Json::num(cli.seed)),
                ("parallel", Json::str(enum_name(&cli.parallel))),
                ("threads", Json::Arr(threads.iter().map(Json::num).collect())),
                ("chunk_size", Json::num(cli.chunk_size)),
                ("walk_stats", Json::Bool(cli.walk_stats)),
                ("allow_slow_naive", Json::Bool(cli.allow_slow_naive)),
                ("csv", Json::opt(cli.csv.as_ref(), |p| Json::str(p.display().to_string()))),
            ]),
        ),
        (
            "mode_plan",
            Json::Arr(
                modes
                    .iter()
                    .map(|&(k, n)| {
                        Json::obj(vec![
                            ("mode", Json::str(mode_name(k))),
                            ("threads", Json::num(n)),
                            ("chunk_size", if k == ModeKind::Level2 { Json::num(cli.chunk_size) } else { Json::Null }),
                        ])
                    })
                    .collect(),
            ),
        ),
        ("params", Json::Arr(configs.iter().map(report::params_json).collect())),
        ("manual_workload", manual),
        (
            "build",
            Json::obj(vec![
                ("profile", Json::str(build)),
                ("git_commit", Json::opt(commit.clone(), Json::str)),
                ("git_dirty", Json::opt(dirty, Json::Bool)),
            ]),
        ),
        (
            "host",
            Json::obj(vec![
                ("os", Json::str(std::env::consts::OS)),
                ("arch", Json::str(std::env::consts::ARCH)),
                ("available_parallelism", Json::num(host_threads)),
            ]),
        ),
        ("files", Json::Arr(report::RUN_FILES.iter().map(|f| Json::str(*f)).collect())),
    ]);
    let mut rows: Vec<(String, String)> = settings.into_iter().map(|(k, v)| (k.to_string(), v)).collect();
    rows.push(("build".into(), build.into()));
    rows.push((
        "git".into(),
        match (commit, dirty) {
            (Some(c), Some(true)) => format!("{} (uncommitted changes)", &c[..c.len().min(12)]),
            (Some(c), _) => c[..c.len().min(12)].to_string(),
            _ => "-".into(),
        },
    ));
    rows.push(("host".into(), format!("{} / {} / {host_threads} logical cores", std::env::consts::OS, std::env::consts::ARCH)));
    (json, rows)
}

fn trial_seed(master: u64, cfg_idx: usize, trial: usize) -> u64 {
    master
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(((cfg_idx as u64) << 32) | trial as u64)
}

fn ms(d: std::time::Duration) -> f64 {
    d.as_secs_f64() * 1e3
}

#[allow(clippy::too_many_arguments)]
fn run_config<W: WalkBackend>(
    cfg_idx: usize,
    n_cfg: usize,
    p: &Params,
    workload: &Workload,
    walk: &W,
    batch_size: Option<usize>,
    exec: &ExecutionMode<'_>,
    cli: &Cli,
) -> ConfigResult {
    let label = match batch_size {
        Some(bs) => format!("{}({bs})", walk.name()),
        None => walk.name().to_string(),
    };
    let mode = match exec.chunk_size() {
        Some(c) => format!("{} x{} chunk {c}", exec.name(), exec.threads()),
        None => format!("{} x{}", exec.name(), exec.threads()),
    };
    eprintln!("[cfg {}/{}] {} | {label} | {mode} | expected walk steps 2tqT = {:.3e}", cfg_idx + 1, n_cfg, p.label(), p.expected_walk_steps() as f64);

    let sizes = SizeReport::compute(p);
    // Resettable per-(config, backend) peak heap.
    let baseline = ALLOC.reset_peak();

    let mut samples = TrialSamples::default();
    let (mut e1, mut e2, mut e3) = (0usize, 0usize, 0usize);
    let mut agg = WalkStats::default();
    let mut walk_time_ns: f64 = 0.0;
    let mut completed = 0usize;

    for trial in 0..cli.trials {
        let mut rng = ChaCha20Rng::seed_from_u64(trial_seed(cli.seed, cfg_idx, trial));
        let (functions, inputs) = match workload {
            Workload::Random => {
                let fs: Vec<_> = (0..p.t).map(|_| AffineFunction::random(p.q, p.tau, &mut rng)).collect();
                let xs: Vec<Vec<u64>> = (0..p.tau).map(|_| (0..p.t).map(|_| rng.gen_range(0..p.q)).collect()).collect();
                (fs, xs)
            }
            Workload::Manual { functions, inputs } => (functions.clone(), inputs.clone()),
        };
        let expected = lhe::plain_eval(&functions, &inputs, p.q);

        let t0 = Instant::now();
        let (sk, ek) = lhe::keygen(p, &mut rng);
        samples.gen_ms.push(ms(t0.elapsed()));

        // Same master seed in every mode -> identical ciphertexts and walks.
        let master_seed: [u8; 32] = rng.r#gen();
        let t0 = Instant::now();
        let cts = parallel::enc_batch(&sk, &inputs, master_seed, exec);
        let enc = ms(t0.elapsed());
        samples.enc_total_ms.push(enc);
        samples.enc_per_ct_ms.push(enc / p.tau as f64);

        let mut ts = WalkStats::default();
        let mut st: Option<&mut WalkStats> = if cli.walk_stats { Some(&mut ts) } else { None };
        let prf_ek = ek.prf();

        let t_eval = Instant::now();
        let t0 = Instant::now();
        let pts = parallel::eval_lincomb_mode(&ek, &functions, &cts, exec);
        let lincomb = ms(t0.elapsed());

        let t0 = Instant::now();
        let r1 = parallel::shrink_check_e1_mode(&ek, &pts, &prf_ek, walk, exec, st.as_deref_mut());
        let shrink_e1 = ms(t0.elapsed());
        let abort = |reason: AbortReason, e1: &mut usize, e2: &mut usize, e3: &mut usize| {
            match reason {
                AbortReason::EventE1 => *e1 += 1,
                AbortReason::EventE2 => *e2 += 1,
                AbortReason::EventE3 => *e3 += 1,
            }
            eprintln!("    trial {}/{}: ABORT (bot, event {reason})", trial + 1, cli.trials);
        };
        if let Err(reason) = r1 {
            abort(reason, &mut e1, &mut e2, &mut e3);
            continue;
        }

        let t0 = Instant::now();
        let r2 = parallel::shrink_walk_mode(&ek, &pts, &prf_ek, walk, exec, st.as_deref_mut());
        let shrink_walk = ms(t0.elapsed());
        let eval_total = ms(t_eval.elapsed());
        let ct = match r2 {
            Ok(ct) => ct,
            Err(reason) => {
                abort(reason, &mut e1, &mut e2, &mut e3);
                continue;
            }
        };

        // Wire round-trip of the compressed ciphertext (outside timed regions).
        let bytes = ct.to_bytes(p.q);
        assert_eq!(bytes.len(), sizes.compressed_ct_serialized_bytes);
        let ct = CompressedCiphertext::from_bytes(&bytes, p.q, p.t).expect("serialization round-trip");

        let prf_sk = sk.prf();
        let t0 = Instant::now();
        let out = parallel::decrypt_mode(&sk, &ct, &prf_sk, walk, exec, st);
        let dec = ms(t0.elapsed());
        let out = out.unwrap_or_else(|e| panic!("Dec failed on a non-bot ciphertext: {e}"));
        assert_eq!(out, expected, "Dec(Eval(Enc(x))) != f(x) for {} trial {trial}", p.label());

        completed += 1;
        samples.eval_lincomb_ms.push(lincomb);
        samples.eval_shrink_e1_ms.push(shrink_e1);
        samples.eval_shrink_walk_ms.push(shrink_walk);
        samples.eval_total_ms.push(eval_total);
        samples.dec_ms.push(dec);
        if cli.walk_stats {
            agg.merge(&ts);
            walk_time_ns += (shrink_e1 + shrink_walk + dec) * 1e6;
        }
        eprintln!(
            "    trial {}/{}: ok  eval {} ({})  dec {} ({})  out {:?}",
            trial + 1,
            cli.trials,
            fmt_ms(eval_total),
            fmt_rate(elts_per_s(p.t, eval_total), "elts"),
            fmt_ms(dec),
            fmt_rate(elts_per_s(p.t, dec), "elts"),
            out
        );
        let _ = std::io::stderr().flush();
    }

    let peak = ALLOC.peak();
    let aborts = e1 + e2 + e3;
    let walk_report = cli.walk_stats.then(|| WalkStatsReport {
        total_prf_evals: agg.prf_evals,
        prf_evals_per_trial: if completed > 0 { agg.prf_evals as f64 / completed as f64 } else { 0.0 },
        mean_pad: if agg.pad_count > 0 { agg.pad_sum as f64 / agg.pad_count as f64 } else { 0.0 },
        max_pad: agg.pad_max,
        t_param: p.t_param(),
        mean_pad_over_t: if agg.pad_count > 0 { agg.pad_sum as f64 / agg.pad_count as f64 / p.t_param() as f64 } else { 0.0 },
        ns_per_step: if agg.prf_evals > 0 { walk_time_ns / agg.prf_evals as f64 } else { 0.0 },
        aborts_e1: e1,
        aborts_e2: e2,
        aborts_e3: e3,
    });

    ConfigResult {
        params: *p,
        workload: workload.name().to_string(),
        backend: walk.name().to_string(),
        batch_size,
        parallel_mode: exec.name().to_string(),
        threads: exec.threads(),
        chunk_size: exec.chunk_size(),
        eval_speedup: None,
        dec_speedup: None,
        trials: cli.trials,
        completed_trials: completed,
        aborts,
        runtime: RuntimeReport::from_samples(&samples),
        sizes,
        peak_heap_bytes: peak,
        peak_heap_delta_bytes: peak.saturating_sub(baseline),
        walk: walk_report,
    }
}

fn main() -> ExitCode {
    let cli = Cli::parse();

    if cfg!(debug_assertions) {
        eprintln!("==================================================================");
        eprintln!("WARNING: debug build — timings are meaningless.");
        eprintln!("         Re-run with `cargo run --release -- ...`.");
        eprintln!("==================================================================");
    }
    if cli.batch_size == 0 {
        eprintln!("error: --batch-size must be >= 1");
        return ExitCode::FAILURE;
    }
    if cli.trials == 0 {
        eprintln!("error: --trials must be >= 1");
        return ExitCode::FAILURE;
    }
    if cli.chunk_size == 0 {
        eprintln!("error: --chunk-size must be >= 1");
        return ExitCode::FAILURE;
    }
    if cli.threads.contains(&0) {
        eprintln!("error: every --threads value must be >= 1");
        return ExitCode::FAILURE;
    }
    let modes = mode_plan(&cli);
    // Refuse a non-empty --out-dir before spending time on the benchmark.
    if let Some(dir) = &cli.out_dir {
        let non_empty = dir.is_file() || std::fs::read_dir(dir).is_ok_and(|mut d| d.next().is_some());
        if non_empty {
            eprintln!("error: --out-dir {} already exists and is not empty", dir.display());
            return ExitCode::FAILURE;
        }
    }
    let started = report::unix_now();

    let (configs, workload) = match build_configs(&cli) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };

    let naive = NaiveWalkBackend::new();
    let batched = BatchedWalkBackend::new(cli.batch_size);
    let run_naive = matches!(cli.backend, BackendChoice::Naive | BackendChoice::Both);
    let run_batched = matches!(cli.backend, BackendChoice::Batched | BackendChoice::Both);
    let naive_modes: Vec<(ModeKind, usize)> = modes.iter().copied().filter(|(k, _)| *k != ModeKind::Level2).collect();
    if run_naive && naive_modes.len() < modes.len() {
        eprintln!("WARNING: level2 requires the batched backend; skipping level2 x naive");
        if !run_batched && naive_modes.is_empty() {
            eprintln!("error: nothing to run (level2 with --backend naive only)");
            return ExitCode::FAILURE;
        }
    }

    let mut results = Vec::new();
    let n_cfg = configs.len();
    for (i, p) in configs.iter().enumerate() {
        if run_naive {
            let steps = p.expected_walk_steps();
            if steps > NAIVE_STEP_LIMIT && !cli.allow_slow_naive {
                eprintln!(
                    "WARNING: skipping naive for {} — expected walk steps 2tqT = {:.3e} > 1e7 (pass --allow-slow-naive to force)",
                    p.label(),
                    steps as f64
                );
            } else {
                for &(kind, threads) in &naive_modes {
                    with_mode(kind, threads, cli.chunk_size, |exec| {
                        results.push(run_config(i, n_cfg, p, &workload, &naive, None, exec, &cli));
                    });
                }
            }
        }
        if run_batched {
            for &(kind, threads) in &modes {
                with_mode(kind, threads, cli.chunk_size, |exec| {
                    results.push(run_config(i, n_cfg, p, &workload, &batched, Some(cli.batch_size), exec, &cli));
                });
            }
        }
    }
    metrics::compute_speedups(&mut results);

    let mut sections: Vec<(String, comfy_table::Table)> = vec![
        ("Table 1 — Runtime breakdown (mean, median below; eval/dec over completed trials only)".into(), metrics::runtime_table(&results)),
        ("Table 2 — Size & memory (ek = 32 B PRF seed only: g is the fixed Ristretto basepoint, B and T derive from Params)".into(), metrics::size_table(&results)),
        ("Throughput — output Z_q elements (t slots per ciphertext) per second, from mean Eval/Dec times".into(), metrics::throughput_table(&results)),
    ];
    if modes.iter().any(|(k, _)| *k != ModeKind::None) {
        sections.push(("Scaling — mean Eval / Dec vs the 1-thread baseline of each (params, backend)".into(), metrics::scaling_table(&results)));
    }
    if cli.walk_stats {
        sections.push(("Table 3 — Walk statistics (completed trials; pads over Shrink + Unshrink walks)".into(), metrics::walk_table(&results)));
    }

    // Naive vs batched speedups when both ran on the same configuration.
    let mut notes = Vec::new();
    for p in &configs {
        let find = |name: &str| results.iter().find(|r| r.params == *p && r.backend == name && r.parallel_mode == "none");
        if let (Some(n), Some(b)) = (find("naive"), find("batched")) {
            let ratio = |a: Option<metrics::MeanMedian>, b: Option<metrics::MeanMedian>| match (a, b) {
                (Some(a), Some(b)) if b.mean > 0.0 => format!("{:.2}x", a.mean / b.mean),
                _ => "n/a".into(),
            };
            notes.push(format!(
                "Speedup batched vs naive [{}]: Eval {}  Dec {}",
                p.label(),
                ratio(n.runtime.eval_total_ms, b.runtime.eval_total_ms),
                ratio(n.runtime.dec_ms, b.runtime.dec_ms)
            ));
        }
    }
    print!("{}", report::tables_text(&sections, &notes));

    if let Some(path) = &cli.csv {
        if let Err(e) = metrics::write_csv(path, &results) {
            eprintln!("error: writing CSV {}: {e}", path.display());
            return ExitCode::FAILURE;
        }
        eprintln!("wrote {} row(s) to {}", results.len(), path.display());
    }
    if let Some(dir) = &cli.out_dir {
        let (run_info, settings) = run_info(&cli, &configs, &workload, &modes, started);
        let rep = report::RunReport {
            run_info,
            command_line: command_line(),
            created_utc: report::iso8601_utc(started),
            settings,
            configs: &configs,
            results: &results,
            sections: &sections,
            notes: &notes,
        };
        if let Err(e) = rep.write(dir) {
            eprintln!("error: writing run directory {}: {e}", dir.display());
            return ExitCode::FAILURE;
        }
        eprintln!("wrote run directory {} ({})", dir.display(), report::RUN_FILES.join(", "));
    }
    ExitCode::SUCCESS
}
