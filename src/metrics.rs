//! Timing aggregation, theoretical / serialized size reports, console tables
//! and CSV output for the benchmark CLI.

use std::path::Path;

use comfy_table::presets::UTF8_FULL_CONDENSED;
use comfy_table::{CellAlignment, ContentArrangement, Table};
use curve25519_dalek::ristretto::RistrettoPoint;

use crate::lhe::CompressedCiphertext;
use crate::params::Params;

// ---------------------------------------------------------------------------
// Timing aggregation
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeanMedian {
    pub mean: f64,
    pub median: f64,
}

/// Mean and median of a sample, `None` if empty.
pub fn mean_median(xs: &[f64]) -> Option<MeanMedian> {
    if xs.is_empty() {
        return None;
    }
    let mean = xs.iter().sum::<f64>() / xs.len() as f64;
    let mut v = xs.to_vec();
    v.sort_by(|a, b| a.partial_cmp(b).expect("no NaN timings"));
    let n = v.len();
    let median = if n % 2 == 1 {
        v[n / 2]
    } else {
        (v[n / 2 - 1] + v[n / 2]) / 2.0
    };
    Some(MeanMedian { mean, median })
}

/// Raw per-trial samples in milliseconds. `gen`/`enc_*` include every trial;
/// `eval_*`/`dec` only completed (non-bot) trials.
#[derive(Clone, Debug, Default)]
pub struct TrialSamples {
    pub gen_ms: Vec<f64>,
    pub enc_total_ms: Vec<f64>,
    pub enc_per_ct_ms: Vec<f64>,
    pub eval_lincomb_ms: Vec<f64>,
    pub eval_shrink_e1_ms: Vec<f64>,
    pub eval_shrink_walk_ms: Vec<f64>,
    pub eval_total_ms: Vec<f64>,
    pub dec_ms: Vec<f64>,
}

#[derive(Clone, Debug, Default)]
pub struct RuntimeReport {
    pub gen_ms: Option<MeanMedian>,
    pub enc_total_ms: Option<MeanMedian>,
    pub enc_per_ct_ms: Option<MeanMedian>,
    pub eval_lincomb_ms: Option<MeanMedian>,
    pub eval_shrink_e1_ms: Option<MeanMedian>,
    pub eval_shrink_walk_ms: Option<MeanMedian>,
    pub eval_total_ms: Option<MeanMedian>,
    pub dec_ms: Option<MeanMedian>,
}

impl RuntimeReport {
    pub fn from_samples(s: &TrialSamples) -> Self {
        RuntimeReport {
            gen_ms: mean_median(&s.gen_ms),
            enc_total_ms: mean_median(&s.enc_total_ms),
            enc_per_ct_ms: mean_median(&s.enc_per_ct_ms),
            eval_lincomb_ms: mean_median(&s.eval_lincomb_ms),
            eval_shrink_e1_ms: mean_median(&s.eval_shrink_e1_ms),
            eval_shrink_walk_ms: mean_median(&s.eval_shrink_walk_ms),
            eval_total_ms: mean_median(&s.eval_total_ms),
            dec_ms: mean_median(&s.dec_ms),
        }
    }

    fn columns(&self) -> [(&'static str, Option<MeanMedian>); 8] {
        [
            ("gen_ms", self.gen_ms),
            ("enc_total_ms", self.enc_total_ms),
            ("enc_per_ct_ms", self.enc_per_ct_ms),
            ("eval_lincomb_ms", self.eval_lincomb_ms),
            ("eval_shrink_e1_ms", self.eval_shrink_e1_ms),
            ("eval_shrink_walk_ms", self.eval_shrink_walk_ms),
            ("eval_total_ms", self.eval_total_ms),
            ("dec_ms", self.dec_ms),
        ]
    }
}

// ---------------------------------------------------------------------------
// Sizes
// ---------------------------------------------------------------------------

/// Theoretical (Lemma 4.4) and concrete key / ciphertext sizes.
#[derive(Clone, Debug, PartialEq)]
pub struct SizeReport {
    /// `32 + 32 t` (PRF seed + `t` scalars).
    pub sk_bytes: usize,
    /// `32` (PRF seed only; `g` is the fixed basepoint, `B`, `T` derive from `Params`).
    pub ek_bytes: usize,
    /// `32 t (t + 1)` per fresh ciphertext.
    pub fresh_ct_theoretical_bytes: usize,
    /// `tau * 32 t (t + 1)` across all inputs.
    pub fresh_ct_theoretical_total_bytes: usize,
    /// `size_of::<RistrettoPoint>() * t (t + 1)`.
    pub fresh_ct_in_memory_bytes: usize,
    /// `256 + t log2 q`.
    pub compressed_ct_theoretical_bits: f64,
    /// `ceil((256 + t log2 q) / 8)`.
    pub compressed_ct_theoretical_bytes: usize,
    /// `32 + ceil(t ceil(log2 q) / 8)`.
    pub compressed_ct_serialized_bytes: usize,
    /// `t log2 q`.
    pub output_plaintext_bits: f64,
    /// `(256 + t log2 q) / (t log2 q)`.
    pub output_ciphertext_rate: f64,
}

impl SizeReport {
    pub fn compute(p: &Params) -> Self {
        let t = p.t;
        let entries = t * (t + 1);
        let pt_bits = t as f64 * (p.q as f64).log2();
        let ct_bits = 256.0 + pt_bits;
        SizeReport {
            sk_bytes: 32 + 32 * t,
            ek_bytes: 32,
            fresh_ct_theoretical_bytes: 32 * entries,
            fresh_ct_theoretical_total_bytes: 32 * entries * p.tau,
            fresh_ct_in_memory_bytes: std::mem::size_of::<RistrettoPoint>() * entries,
            compressed_ct_theoretical_bits: ct_bits,
            compressed_ct_theoretical_bytes: (ct_bits / 8.0).ceil() as usize,
            compressed_ct_serialized_bytes: CompressedCiphertext::serialized_len(p.q, t),
            output_plaintext_bits: pt_bits,
            output_ciphertext_rate: ct_bits / pt_bits,
        }
    }
}

// ---------------------------------------------------------------------------
// Walk statistics
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Default, PartialEq)]
pub struct WalkStatsReport {
    /// Total PRF evaluations over completed trials (Shrink E1 + walks + Dec).
    pub total_prf_evals: u64,
    pub prf_evals_per_trial: f64,
    /// Mean / max forward-walk pad (Shrink and Unshrink) vs `T`.
    pub mean_pad: f64,
    pub max_pad: u64,
    pub t_param: u128,
    pub mean_pad_over_t: f64,
    /// Walk time (E1 + Shrink walk + Dec) divided by PRF evaluations.
    pub ns_per_step: f64,
    pub aborts_e1: usize,
    pub aborts_e2: usize,
    pub aborts_e3: usize,
}

impl WalkStatsReport {
    /// PRF steps per second (`1e9 / ns_per_step`).
    pub fn steps_per_s(&self) -> f64 {
        if self.ns_per_step > 0.0 { 1e9 / self.ns_per_step } else { 0.0 }
    }
}

// ---------------------------------------------------------------------------
// Per-configuration result
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct ConfigResult {
    pub params: Params,
    pub workload: String,
    pub backend: String,
    pub batch_size: Option<usize>,
    /// Execution mode: `none` | `level1` | `level2`.
    pub parallel_mode: String,
    /// Rayon worker count (1 for `none`).
    pub threads: usize,
    /// Level 2 chunk size (`None` for `none` / `level1`).
    pub chunk_size: Option<u64>,
    /// `baseline.eval_total_ms / eval_total_ms` (see [`compute_speedups`]).
    pub eval_speedup: Option<f64>,
    /// `baseline.dec_ms / dec_ms` (see [`compute_speedups`]).
    pub dec_speedup: Option<f64>,
    pub trials: usize,
    pub completed_trials: usize,
    pub aborts: usize,
    pub runtime: RuntimeReport,
    pub sizes: SizeReport,
    pub peak_heap_bytes: usize,
    pub peak_heap_delta_bytes: usize,
    pub walk: Option<WalkStatsReport>,
}

/// Output-element throughput: `t` Z_q plaintext slots per Eval / Dec,
/// divided by the mean time over completed trials.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Throughput {
    /// `t / mean(eval_total)` — slots evaluated + compressed per second.
    pub eval_elts_per_s: Option<f64>,
    /// `t / mean(dec)` — slots decrypted per second.
    pub dec_elts_per_s: Option<f64>,
    /// `t / (mean(eval_total) + mean(dec))` — end-to-end slots per second.
    pub eval_dec_elts_per_s: Option<f64>,
}

impl Throughput {
    pub fn compute(t: usize, rt: &RuntimeReport) -> Self {
        let rate = |ms: f64| (ms > 0.0).then(|| t as f64 / (ms / 1e3));
        let eval = rt.eval_total_ms.map(|m| m.mean);
        let dec = rt.dec_ms.map(|m| m.mean);
        Throughput {
            eval_elts_per_s: eval.and_then(rate),
            dec_elts_per_s: dec.and_then(rate),
            eval_dec_elts_per_s: eval.zip(dec).and_then(|(e, d)| rate(e + d)),
        }
    }
}

/// Per-trial throughput `t / seconds`.
pub fn elts_per_s(t: usize, ms: f64) -> f64 {
    t as f64 / (ms / 1e3)
}

impl ConfigResult {
    pub fn throughput(&self) -> Throughput {
        Throughput::compute(self.params.t, &self.runtime)
    }

    pub fn backend_label(&self) -> String {
        match self.batch_size {
            Some(bs) => format!("{}({bs})", self.backend),
            None => self.backend.clone(),
        }
    }

    /// e.g. `none`, `level1 x4`, `level2 x4 c8192`.
    pub fn mode_label(&self) -> String {
        match (self.parallel_mode.as_str(), self.chunk_size) {
            ("none", _) => "none".into(),
            (m, Some(c)) => format!("{m} x{} c{c}", self.threads),
            (m, None) => format!("{m} x{}", self.threads),
        }
    }
}

/// Fill `eval_speedup` / `dec_speedup` for every row.
///
/// Rows are grouped by `(params, workload, backend, batch_size)`. The
/// reference is the group's `none` row (threads = 1) if present, else its
/// first `threads = 1` row; groups without a 1-thread row get no speedups.
pub fn compute_speedups(results: &mut [ConfigResult]) {
    let key = |r: &ConfigResult| (r.params, r.workload.clone(), r.backend.clone(), r.batch_size);
    let mean = |m: Option<MeanMedian>| m.map(|m| m.mean).filter(|&x| x > 0.0);
    let baselines: Vec<Option<(Option<f64>, Option<f64>)>> = results
        .iter()
        .map(|r| {
            let group = || results.iter().filter(|b| key(b) == key(r) && b.threads == 1);
            group()
                .find(|b| b.parallel_mode == "none")
                .or_else(|| group().next())
                .map(|b| (mean(b.runtime.eval_total_ms), mean(b.runtime.dec_ms)))
        })
        .collect();
    for (r, base) in results.iter_mut().zip(baselines) {
        let ratio = |b: Option<f64>, x: Option<f64>| b.zip(x).map(|(b, x)| b / x);
        let (be, bd) = base.unwrap_or((None, None));
        r.eval_speedup = ratio(be, mean(r.runtime.eval_total_ms));
        r.dec_speedup = ratio(bd, mean(r.runtime.dec_ms));
    }
}

// ---------------------------------------------------------------------------
// Formatting
// ---------------------------------------------------------------------------

/// Human-friendly duration from milliseconds.
pub fn fmt_ms(ms: f64) -> String {
    if ms >= 1000.0 {
        format!("{:.3} s", ms / 1000.0)
    } else if ms >= 1.0 {
        format!("{ms:.2} ms")
    } else {
        format!("{:.1} µs", ms * 1000.0)
    }
}

fn fmt_mm(m: Option<MeanMedian>) -> String {
    match m {
        Some(m) => format!("{}\n(med {})", fmt_ms(m.mean), fmt_ms(m.median)),
        None => "—".into(),
    }
}

/// Human-friendly rate, e.g. `1.27 elts/s`, `3.45 k/s`.
pub fn fmt_rate(x: f64, unit: &str) -> String {
    if x >= 1e6 {
        format!("{:.2} M{unit}/s", x / 1e6)
    } else if x >= 1e3 {
        format!("{:.2} k{unit}/s", x / 1e3)
    } else {
        format!("{x:.3} {unit}/s")
    }
}

fn fmt_opt_rate(x: Option<f64>, unit: &str) -> String {
    x.map(|v| fmt_rate(v, unit)).unwrap_or_else(|| "—".into())
}

/// Human-friendly byte count.
pub fn fmt_bytes(n: usize) -> String {
    const KIB: f64 = 1024.0;
    let x = n as f64;
    if x >= KIB * KIB {
        format!("{:.2} MiB", x / (KIB * KIB))
    } else if x >= KIB {
        format!("{:.1} KiB", x / KIB)
    } else {
        format!("{n} B")
    }
}

fn new_table(header: Vec<&str>) -> Table {
    let mut t = Table::new();
    t.load_preset(UTF8_FULL_CONDENSED)
        .set_content_arrangement(ContentArrangement::Disabled)
        .set_header(header);
    t
}

fn right_align(t: &mut Table, from: usize) {
    let n = t.column_count();
    for i in from..n {
        if let Some(c) = t.column_mut(i) {
            c.set_cell_alignment(CellAlignment::Right);
        }
    }
}

/// Table 1 — runtime breakdown (mean, median beneath).
pub fn runtime_table(results: &[ConfigResult]) -> Table {
    let mut t = new_table(vec![
        "params", "backend", "mode", "done/aborts", "Gen", "Enc total", "Enc /ct", "Eval lincomb",
        "Shrink E1", "Shrink walk", "Eval total", "Dec",
    ]);
    for r in results {
        let rt = &r.runtime;
        t.add_row(vec![
            r.params.label(),
            r.backend_label(),
            r.mode_label(),
            format!("{}/{}", r.completed_trials, r.aborts),
            fmt_mm(rt.gen_ms),
            fmt_mm(rt.enc_total_ms),
            fmt_mm(rt.enc_per_ct_ms),
            fmt_mm(rt.eval_lincomb_ms),
            fmt_mm(rt.eval_shrink_e1_ms),
            fmt_mm(rt.eval_shrink_walk_ms),
            fmt_mm(rt.eval_total_ms),
            fmt_mm(rt.dec_ms),
        ]);
    }
    right_align(&mut t, 3);
    t
}

/// Table 2 — sizes and per-configuration peak heap.
pub fn size_table(results: &[ConfigResult]) -> Table {
    let mut t = new_table(vec![
        "params", "backend", "mode", "sk", "ek", "fresh ct (theory)", "fresh ct x tau", "fresh ct (mem)",
        "cmp ct theory", "cmp ct ser.", "out pt bits", "rate", "peak heap", "peak Δ",
    ]);
    for r in results {
        let s = &r.sizes;
        t.add_row(vec![
            r.params.label(),
            r.backend_label(),
            r.mode_label(),
            fmt_bytes(s.sk_bytes),
            fmt_bytes(s.ek_bytes),
            fmt_bytes(s.fresh_ct_theoretical_bytes),
            fmt_bytes(s.fresh_ct_theoretical_total_bytes),
            fmt_bytes(s.fresh_ct_in_memory_bytes),
            format!(
                "{:.2} b / {} B",
                s.compressed_ct_theoretical_bits, s.compressed_ct_theoretical_bytes
            ),
            fmt_bytes(s.compressed_ct_serialized_bytes),
            format!("{:.2}", s.output_plaintext_bits),
            format!("{:.2}", s.output_ciphertext_rate),
            fmt_bytes(r.peak_heap_bytes),
            fmt_bytes(r.peak_heap_delta_bytes),
        ]);
    }
    right_align(&mut t, 3);
    t
}

/// Throughput summary: output Z_q elements per second (and PRF steps/s with `--walk-stats`).
pub fn throughput_table(results: &[ConfigResult]) -> Table {
    let mut t = new_table(vec![
        "params", "backend", "mode", "elts (t)", "Eval elts/s", "Dec elts/s", "Eval+Dec elts/s", "PRF steps/s",
    ]);
    for r in results {
        let tp = r.throughput();
        t.add_row(vec![
            r.params.label(),
            r.backend_label(),
            r.mode_label(),
            r.params.t.to_string(),
            fmt_opt_rate(tp.eval_elts_per_s, "elts"),
            fmt_opt_rate(tp.dec_elts_per_s, "elts"),
            fmt_opt_rate(tp.eval_dec_elts_per_s, "elts"),
            fmt_opt_rate(r.walk.as_ref().map(|w| w.steps_per_s()), "steps"),
        ]);
    }
    right_align(&mut t, 3);
    t
}

/// Table 3 — walk statistics (only with `--walk-stats`).
pub fn walk_table(results: &[ConfigResult]) -> Table {
    let mut t = new_table(vec![
        "params", "backend", "mode", "PRF evals", "evals/trial", "mean pad", "max pad", "T",
        "mean pad / T", "ns/step", "steps/s", "E1", "E2", "E3",
    ]);
    for r in results {
        if let Some(w) = &r.walk {
            t.add_row(vec![
                r.params.label(),
                r.backend_label(),
                r.mode_label(),
                w.total_prf_evals.to_string(),
                format!("{:.0}", w.prf_evals_per_trial),
                format!("{:.1}", w.mean_pad),
                w.max_pad.to_string(),
                w.t_param.to_string(),
                format!("{:.3}", w.mean_pad_over_t),
                format!("{:.1}", w.ns_per_step),
                fmt_rate(w.steps_per_s(), "steps"),
                w.aborts_e1.to_string(),
                w.aborts_e2.to_string(),
                w.aborts_e3.to_string(),
            ]);
        }
    }
    right_align(&mut t, 3);
    t
}

/// Multithreading scaling: mean Eval / Dec and speedups vs the 1-thread baseline.
pub fn scaling_table(results: &[ConfigResult]) -> Table {
    let mut t = new_table(vec![
        "params", "backend", "mode", "threads", "chunk", "Eval total", "Dec", "Eval speedup", "Dec speedup",
    ]);
    let mean = |m: Option<MeanMedian>| m.map(|m| fmt_ms(m.mean)).unwrap_or_else(|| "—".into());
    let x = |v: Option<f64>| v.map(fmt_speedup).unwrap_or_else(|| "-".into());
    for r in results {
        t.add_row(vec![
            r.params.label(),
            r.backend_label(),
            r.parallel_mode.clone(),
            r.threads.to_string(),
            r.chunk_size.map(|c| c.to_string()).unwrap_or_else(|| "-".into()),
            mean(r.runtime.eval_total_ms),
            mean(r.runtime.dec_ms),
            x(r.eval_speedup),
            x(r.dec_speedup),
        ]);
    }
    right_align(&mut t, 3);
    t
}

/// e.g. `3.42x`.
pub fn fmt_speedup(x: f64) -> String {
    format!("{x:.2}x")
}

// ---------------------------------------------------------------------------
// CSV
// ---------------------------------------------------------------------------

const RUNTIME_COLS: [&str; 8] = [
    "gen_ms",
    "enc_total_ms",
    "enc_per_ct_ms",
    "eval_lincomb_ms",
    "eval_shrink_e1_ms",
    "eval_shrink_walk_ms",
    "eval_total_ms",
    "dec_ms",
];

const WALK_COLS: [&str; 11] = [
    "walk_total_prf_evals",
    "walk_prf_evals_per_trial",
    "walk_mean_pad",
    "walk_max_pad",
    "walk_mean_pad_over_t",
    "walk_ns_per_step",
    "walk_steps_per_s",
    "aborts_e1",
    "aborts_e2",
    "aborts_e3",
    "walk_stats_enabled",
];

/// CSV header (one row per `(params, backend)` aggregate).
pub fn csv_header() -> Vec<String> {
    let mut h: Vec<String> = [
        "lambda", "c", "q", "tau", "t", "B", "T", "lambda_T", "max_dec_steps", "workload",
        "backend", "batch_size", "parallel_mode", "threads", "chunk_size", "trials", "completed_trials", "aborts",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    for c in RUNTIME_COLS {
        h.push(format!("{c}_mean"));
        h.push(format!("{c}_median"));
    }
    h.extend(
        ["eval_elts_per_s", "dec_elts_per_s", "eval_dec_elts_per_s", "eval_speedup", "dec_speedup"]
            .iter()
            .map(|s| s.to_string()),
    );
    h.extend(
        [
            "sk_bytes",
            "ek_bytes",
            "fresh_ct_theoretical_bytes",
            "fresh_ct_theoretical_total_bytes",
            "fresh_ct_in_memory_bytes",
            "compressed_ct_theoretical_bits",
            "compressed_ct_theoretical_bytes",
            "compressed_ct_serialized_bytes",
            "output_plaintext_bits",
            "output_ciphertext_rate",
            "peak_heap_bytes",
            "peak_heap_delta_bytes",
        ]
        .iter()
        .map(|s| s.to_string()),
    );
    h.extend(WALK_COLS.iter().map(|s| s.to_string()));
    h
}

/// One CSV record matching [`csv_header`]; walk columns empty when disabled.
pub fn csv_record(r: &ConfigResult) -> Vec<String> {
    let p = &r.params;
    let mut v = vec![
        p.lambda.to_string(),
        p.c.to_string(),
        p.q.to_string(),
        p.tau.to_string(),
        p.t.to_string(),
        p.b_bound().to_string(),
        p.t_param().to_string(),
        p.lambda_t().to_string(),
        p.max_dec_steps().to_string(),
        r.workload.clone(),
        r.backend.clone(),
        r.batch_size.map(|b| b.to_string()).unwrap_or_default(),
        r.parallel_mode.clone(),
        r.threads.to_string(),
        r.chunk_size.map(|c| c.to_string()).unwrap_or_default(),
        r.trials.to_string(),
        r.completed_trials.to_string(),
        r.aborts.to_string(),
    ];
    for (_, m) in r.runtime.columns() {
        match m {
            Some(m) => {
                v.push(format!("{:.6}", m.mean));
                v.push(format!("{:.6}", m.median));
            }
            None => {
                v.push(String::new());
                v.push(String::new());
            }
        }
    }
    let tp = r.throughput();
    let f = |x: Option<f64>| x.map(|v| format!("{v:.6}")).unwrap_or_default();
    v.extend([f(tp.eval_elts_per_s), f(tp.dec_elts_per_s), f(tp.eval_dec_elts_per_s)]);
    v.extend([f(r.eval_speedup), f(r.dec_speedup)]);
    let s = &r.sizes;
    v.extend([
        s.sk_bytes.to_string(),
        s.ek_bytes.to_string(),
        s.fresh_ct_theoretical_bytes.to_string(),
        s.fresh_ct_theoretical_total_bytes.to_string(),
        s.fresh_ct_in_memory_bytes.to_string(),
        format!("{:.4}", s.compressed_ct_theoretical_bits),
        s.compressed_ct_theoretical_bytes.to_string(),
        s.compressed_ct_serialized_bytes.to_string(),
        format!("{:.4}", s.output_plaintext_bits),
        format!("{:.6}", s.output_ciphertext_rate),
        r.peak_heap_bytes.to_string(),
        r.peak_heap_delta_bytes.to_string(),
    ]);
    match &r.walk {
        Some(w) => v.extend([
            w.total_prf_evals.to_string(),
            format!("{:.2}", w.prf_evals_per_trial),
            format!("{:.3}", w.mean_pad),
            w.max_pad.to_string(),
            format!("{:.6}", w.mean_pad_over_t),
            format!("{:.3}", w.ns_per_step),
            format!("{:.1}", w.steps_per_s()),
            w.aborts_e1.to_string(),
            w.aborts_e2.to_string(),
            w.aborts_e3.to_string(),
            "true".into(),
        ]),
        None => {
            v.extend(std::iter::repeat_n(String::new(), WALK_COLS.len() - 1));
            v.push("false".into());
        }
    }
    v
}

/// Write all aggregates to `path`.
pub fn write_csv(path: &Path, results: &[ConfigResult]) -> Result<(), csv::Error> {
    let mut w = csv::Writer::from_path(path)?;
    w.write_record(csv_header())?;
    for r in results {
        w.write_record(csv_record(r))?;
    }
    w.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mean_median_works() {
        assert_eq!(mean_median(&[]), None);
        let m = mean_median(&[3.0, 1.0, 2.0]).unwrap();
        assert_eq!((m.mean, m.median), (2.0, 2.0));
        let m = mean_median(&[4.0, 1.0, 2.0, 3.0]).unwrap();
        assert_eq!((m.mean, m.median), (2.5, 2.5));
    }

    #[test]
    fn size_report_smoke() {
        let p = Params::preset("smoke").unwrap();
        let s = SizeReport::compute(&p);
        assert_eq!(s.sk_bytes, 96);
        assert_eq!(s.ek_bytes, 32);
        assert_eq!(s.fresh_ct_theoretical_bytes, 192);
        assert_eq!(s.compressed_ct_serialized_bytes, 33);
        assert_eq!(s.compressed_ct_theoretical_bytes, 33);
        assert!((s.output_plaintext_bits - 2.0 * 3f64.log2()).abs() < 1e-12);
    }

    #[test]
    fn throughput_from_means() {
        let mm = |ms| Some(MeanMedian { mean: ms, median: ms });
        let rt = RuntimeReport { eval_total_ms: mm(500.0), dec_ms: mm(1500.0), ..Default::default() };
        let tp = Throughput::compute(4, &rt);
        assert_eq!(tp.eval_elts_per_s, Some(8.0));
        assert_eq!(tp.dec_elts_per_s, Some(4.0 / 1.5));
        assert_eq!(tp.eval_dec_elts_per_s, Some(2.0));
        assert_eq!(Throughput::compute(4, &RuntimeReport::default()), Throughput::default());
        assert_eq!(elts_per_s(2, 250.0), 8.0);
    }

    #[test]
    fn csv_header_matches_record() {
        let p = Params::preset("smoke").unwrap();
        let r = ConfigResult {
            params: p,
            workload: "random".into(),
            backend: "naive".into(),
            batch_size: None,
            parallel_mode: "none".into(),
            threads: 1,
            chunk_size: None,
            eval_speedup: None,
            dec_speedup: None,
            trials: 1,
            completed_trials: 1,
            aborts: 0,
            runtime: RuntimeReport::default(),
            sizes: SizeReport::compute(&p),
            peak_heap_bytes: 0,
            peak_heap_delta_bytes: 0,
            walk: None,
        };
        assert_eq!(csv_header().len(), csv_record(&r).len());
        let r = ConfigResult {
            walk: Some(WalkStatsReport::default()),
            ..r
        };
        assert_eq!(csv_header().len(), csv_record(&r).len());
    }

    #[test]
    fn speedups_use_one_thread_baseline() {
        let p = Params::preset("smoke").unwrap();
        let mm = |ms| Some(MeanMedian { mean: ms, median: ms });
        let row = |mode: &str, threads: usize, eval: f64, dec: f64| ConfigResult {
            params: p,
            workload: "random".into(),
            backend: "batched".into(),
            batch_size: Some(128),
            parallel_mode: mode.into(),
            threads,
            chunk_size: (mode == "level2").then_some(8192),
            eval_speedup: None,
            dec_speedup: None,
            trials: 1,
            completed_trials: 1,
            aborts: 0,
            runtime: RuntimeReport { eval_total_ms: mm(eval), dec_ms: mm(dec), ..Default::default() },
            sizes: SizeReport::compute(&p),
            peak_heap_bytes: 0,
            peak_heap_delta_bytes: 0,
            walk: None,
        };
        // `none` is preferred over an earlier 1-thread level1 row.
        let mut rs = vec![row("level1", 1, 90.0, 90.0), row("none", 1, 100.0, 200.0), row("level2", 4, 25.0, 40.0)];
        compute_speedups(&mut rs);
        assert_eq!(rs[1].eval_speedup, Some(1.0));
        assert_eq!((rs[2].eval_speedup, rs[2].dec_speedup), (Some(4.0), Some(5.0)));
        // No `none`: first 1-thread row; no 1-thread row: no speedups.
        let mut rs = vec![row("level1", 4, 50.0, 50.0), row("level1", 1, 100.0, 100.0)];
        compute_speedups(&mut rs);
        assert_eq!(rs[0].eval_speedup, Some(2.0));
        let mut rs = vec![row("level1", 4, 50.0, 50.0)];
        compute_speedups(&mut rs);
        assert_eq!(rs[0].eval_speedup, None);
        assert_eq!(fmt_speedup(3.4199), "3.42x");
        assert_eq!(rs[0].mode_label(), "level1 x4");
        assert_eq!(csv_record(&rs[0]).len(), csv_header().len());
    }
}
