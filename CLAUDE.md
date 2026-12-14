# Project rules
- Follow `PLAN.md` strictly (Construction C.3, pinned crate versions, 4-layer tests).
- Always run tests and benchmarks with `--release`.
- NEVER run `--preset large` or `preset all` during automated validation (takes tens of minutes to hours).
- Make small clean git commits after each major milestone passes tests.
- Do not weaken, skip, or delete assertions in `tests/correctness.rs` to make tests pass.
