//! Self-contained run directories for the benchmark CLI (`--out-dir`).
//!
//! ```text
//! <out-dir>/
//!   run.json      inputs: command line, resolved settings, parameter sets
//!                 (with derived B, T, lambda*T, max_dec_steps), mode plan,
//!                 build / host / git info
//!   results.csv   one aggregate row per (params, backend, mode, threads)
//!   report.md     run settings, parameter sets and every table as Markdown
//!   tables.txt    the console tables, verbatim
//! ```

use std::fmt::Write as _;
use std::fs;
use std::io;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use comfy_table::Table;

use crate::metrics::{self, ConfigResult};
use crate::params::Params;

// ---------------------------------------------------------------------------
// Minimal JSON (no serde dependency)
// ---------------------------------------------------------------------------

/// A JSON value; `Num` holds an already-formatted number.
#[derive(Clone, Debug, PartialEq)]
pub enum Json {
    Null,
    Bool(bool),
    Num(String),
    Str(String),
    Arr(Vec<Json>),
    Obj(Vec<(String, Json)>),
}

impl Json {
    pub fn num(x: impl ToString) -> Json {
        Json::Num(x.to_string())
    }
    pub fn str(s: impl Into<String>) -> Json {
        Json::Str(s.into())
    }
    pub fn obj(pairs: Vec<(&str, Json)>) -> Json {
        Json::Obj(pairs.into_iter().map(|(k, v)| (k.to_string(), v)).collect())
    }
    pub fn opt<T>(x: Option<T>, f: impl FnOnce(T) -> Json) -> Json {
        x.map_or(Json::Null, f)
    }

    /// Pretty-printed with two-space indentation.
    pub fn render(&self) -> String {
        let mut out = String::new();
        self.write(&mut out, 0);
        out.push('\n');
        out
    }

    fn write(&self, out: &mut String, depth: usize) {
        let pad = |out: &mut String, d: usize| out.extend(std::iter::repeat_n("  ", d));
        match self {
            Json::Null => out.push_str("null"),
            Json::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Json::Num(n) => out.push_str(n),
            Json::Str(s) => write_json_str(out, s),
            Json::Arr(v) if v.is_empty() => out.push_str("[]"),
            Json::Obj(v) if v.is_empty() => out.push_str("{}"),
            Json::Arr(v) => {
                // Arrays of scalars stay on one line.
                if v.iter().all(|x| !matches!(x, Json::Arr(_) | Json::Obj(_))) {
                    out.push('[');
                    for (i, x) in v.iter().enumerate() {
                        if i > 0 {
                            out.push_str(", ");
                        }
                        x.write(out, depth);
                    }
                    out.push(']');
                    return;
                }
                out.push_str("[\n");
                for (i, x) in v.iter().enumerate() {
                    pad(out, depth + 1);
                    x.write(out, depth + 1);
                    out.push_str(if i + 1 < v.len() { ",\n" } else { "\n" });
                }
                pad(out, depth);
                out.push(']');
            }
            Json::Obj(v) => {
                out.push_str("{\n");
                for (i, (k, x)) in v.iter().enumerate() {
                    pad(out, depth + 1);
                    write_json_str(out, k);
                    out.push_str(": ");
                    x.write(out, depth + 1);
                    out.push_str(if i + 1 < v.len() { ",\n" } else { "\n" });
                }
                pad(out, depth);
                out.push('}');
            }
        }
    }
}

fn write_json_str(out: &mut String, s: &str) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// A parameter set with every derived quantity.
pub fn params_json(p: &Params) -> Json {
    Json::obj(vec![
        ("label", Json::str(p.label())),
        ("lambda", Json::num(p.lambda)),
        ("c", Json::num(p.c)),
        ("q", Json::num(p.q)),
        ("tau", Json::num(p.tau)),
        ("t", Json::num(p.t)),
        ("B", Json::num(p.b_bound())),
        ("T", Json::num(p.t_param())),
        ("lambda_T", Json::num(p.lambda_t())),
        ("max_dec_steps", Json::num(p.max_dec_steps())),
        ("expected_walk_steps_2tqT", Json::num(p.expected_walk_steps())),
    ])
}

// ---------------------------------------------------------------------------
// Markdown
// ---------------------------------------------------------------------------

fn md_cell(s: &str) -> String {
    s.trim().replace('|', "\\|").replace('\n', "<br>")
}

/// Render a comfy-table as a GitHub-flavoured Markdown table (multi-line
/// cells joined with `<br>`).
pub fn table_to_markdown(t: &Table) -> String {
    let mut out = String::new();
    let row = |cells: Vec<String>| format!("| {} |\n", cells.join(" | "));
    let header: Vec<String> = t
        .header()
        .map(|h| h.cell_iter().map(|c| md_cell(&c.content())).collect())
        .unwrap_or_default();
    let width = t.row_iter().map(|r| r.cell_count()).fold(header.len(), usize::max);
    let header = if header.is_empty() { vec![String::new(); width] } else { header };
    out.push_str(&row(header));
    out.push_str(&row(vec!["---".into(); width]));
    for r in t.row_iter() {
        let mut cells: Vec<String> = r.cell_iter().map(|c| md_cell(&c.content())).collect();
        cells.resize(width, String::new());
        out.push_str(&row(cells));
    }
    out
}

/// Markdown table of the parameter sets and their derived values.
pub fn params_markdown(configs: &[Params]) -> String {
    let mut out = String::from(
        "| params | lambda | c | q | tau | t | B | T | lambda*T | max_dec_steps | 2tqT |\n\
         | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |\n",
    );
    for p in configs {
        let _ = writeln!(
            out,
            "| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {:.3e} |",
            p.label(),
            p.lambda,
            p.c,
            p.q,
            p.tau,
            p.t,
            p.b_bound(),
            p.t_param(),
            p.lambda_t(),
            p.max_dec_steps(),
            p.expected_walk_steps() as f64
        );
    }
    out
}

// ---------------------------------------------------------------------------
// Run metadata
// ---------------------------------------------------------------------------

/// UTC `YYYY-MM-DDTHH:MM:SSZ` for a Unix timestamp.
pub fn iso8601_utc(unix_secs: u64) -> String {
    let days = (unix_secs / 86_400) as i64;
    let secs = unix_secs % 86_400;
    // Howard Hinnant's civil_from_days.
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!("{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z", secs / 3600, secs / 60 % 60, secs % 60)
}

/// Seconds since the Unix epoch.
pub fn unix_now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

/// `(commit, dirty)` of the current working tree, if `git` is available.
pub fn git_state() -> (Option<String>, Option<bool>) {
    let run = |args: &[&str]| {
        std::process::Command::new("git")
            .args(args)
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
    };
    let commit = run(&["rev-parse", "HEAD"]);
    let dirty = commit
        .as_ref()
        .and_then(|_| run(&["status", "--porcelain", "--untracked-files=no"]))
        .map(|s| !s.is_empty());
    (commit, dirty)
}

/// Everything needed to write a run directory.
pub struct RunReport<'a> {
    /// `run.json` contents (inputs and environment).
    pub run_info: Json,
    /// Human-readable command line.
    pub command_line: String,
    pub created_utc: String,
    /// `(key, value)` settings shown in `report.md`.
    pub settings: Vec<(String, String)>,
    pub configs: &'a [Params],
    pub results: &'a [ConfigResult],
    /// `(title, table)` in display order.
    pub sections: &'a [(String, Table)],
    /// Free-form lines after the tables (e.g. backend speedups).
    pub notes: &'a [String],
}

pub const RUN_FILES: [&str; 4] = ["run.json", "results.csv", "report.md", "tables.txt"];

/// The console tables exactly as printed to stdout.
pub fn tables_text(sections: &[(String, Table)], notes: &[String]) -> String {
    let mut out = String::new();
    for (title, table) in sections {
        let _ = writeln!(out, "\n{title}\n{table}");
    }
    for n in notes {
        let _ = writeln!(out, "{n}");
    }
    out
}

impl RunReport<'_> {
    fn markdown(&self) -> String {
        let mut md = String::new();
        let _ = writeln!(md, "# Benchmark report — Construction C.3\n");
        let _ = writeln!(md, "Created {} · {} result row(s)\n", self.created_utc, self.results.len());
        let _ = writeln!(md, "```sh\n{}\n```\n", self.command_line);
        md.push_str("## Run settings\n\n| setting | value |\n| --- | --- |\n");
        for (k, v) in &self.settings {
            let _ = writeln!(md, "| {} | {} |", md_cell(k), md_cell(v));
        }
        md.push_str("\n## Parameter sets\n\n");
        md.push_str(&params_markdown(self.configs));
        for (title, table) in self.sections {
            let _ = write!(md, "\n## {title}\n\n{}", table_to_markdown(table));
        }
        if !self.notes.is_empty() {
            md.push_str("\n## Notes\n\n");
            for n in self.notes {
                let _ = writeln!(md, "* {n}");
            }
        }
        md.push_str("\n## Files\n\n");
        md.push_str("* `run.json` — command line, resolved settings, parameter sets, mode plan, build/host/git info\n");
        md.push_str("* `results.csv` — one aggregate row per (params, backend, mode, threads)\n");
        md.push_str("* `report.md` — this document\n");
        md.push_str("* `tables.txt` — console tables, verbatim\n");
        md
    }

    /// Create `dir` (refusing a non-empty existing directory) and write all
    /// [`RUN_FILES`].
    pub fn write(&self, dir: &Path) -> io::Result<()> {
        if dir.exists() {
            if !dir.is_dir() {
                return Err(io::Error::new(io::ErrorKind::AlreadyExists, "path exists and is not a directory"));
            }
            if fs::read_dir(dir)?.next().is_some() {
                return Err(io::Error::new(
                    io::ErrorKind::AlreadyExists,
                    "directory is not empty (choose a new --out-dir)",
                ));
            }
        }
        fs::create_dir_all(dir)?;
        fs::write(dir.join("run.json"), self.run_info.render())?;
        metrics::write_csv(&dir.join("results.csv"), self.results).map_err(io::Error::other)?;
        fs::write(dir.join("report.md"), self.markdown())?;
        fs::write(dir.join("tables.txt"), tables_text(self.sections, self.notes))?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_render_and_escape() {
        let j = Json::obj(vec![
            ("a", Json::num(1)),
            ("s", Json::str("x\"y\\z\n")),
            ("l", Json::Arr(vec![Json::num(1), Json::num(2)])),
            ("o", Json::obj(vec![("n", Json::Null), ("b", Json::Bool(true))])),
            ("e", Json::Arr(vec![])),
        ]);
        assert_eq!(
            j.render(),
            "{\n  \"a\": 1,\n  \"s\": \"x\\\"y\\\\z\\n\",\n  \"l\": [1, 2],\n  \"o\": {\n    \"n\": null,\n    \"b\": true\n  },\n  \"e\": []\n}\n"
        );
    }

    #[test]
    fn iso8601() {
        assert_eq!(iso8601_utc(0), "1970-01-01T00:00:00Z");
        assert_eq!(iso8601_utc(951_782_400), "2000-02-29T00:00:00Z");
        assert_eq!(iso8601_utc(1_798_761_599), "2026-12-31T23:59:59Z");
    }

    #[test]
    fn markdown_table() {
        let mut t = Table::new();
        t.set_header(vec!["a", "b|c"]);
        t.add_row(vec!["1\n(med 2)", "x"]);
        assert_eq!(table_to_markdown(&t), "| a | b\\|c |\n| --- | --- |\n| 1<br>(med 2) | x |\n");
    }

    #[test]
    fn write_refuses_non_empty_dir() {
        let dir = std::env::temp_dir().join(format!("lpn_omr_report_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let p = Params::preset("smoke").unwrap();
        let rep = RunReport {
            run_info: Json::obj(vec![("x", Json::num(1))]),
            command_line: "bench".into(),
            created_utc: iso8601_utc(0),
            settings: vec![("trials".into(), "1".into())],
            configs: &[p],
            results: &[],
            sections: &[],
            notes: &[],
        };
        rep.write(&dir).unwrap();
        for f in RUN_FILES {
            assert!(dir.join(f).is_file(), "{f} missing");
        }
        assert!(fs::read_to_string(dir.join("report.md")).unwrap().contains("| l=8 c=1 q=3 tau=2 t=2 | 8 |"));
        assert_eq!(rep.write(&dir).unwrap_err().kind(), io::ErrorKind::AlreadyExists);
        fs::remove_dir_all(&dir).unwrap();
    }
}
