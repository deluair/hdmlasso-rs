# Codebase ledger

| File | Responsibility | Invariants checked |
|---|---|---|
| `crates/hdmlasso-core/src/lib.rs` | CSC validation, sparse products and prediction | Monotone pointers, unique sorted in-range rows, finite values |
| `crates/hdmlasso-core/src/path.rs` | Family scores, penalty maps, working sets, backtracking | Positive descending λ, full inactive score scan, explicit iteration limits |
| `crates/hdmlasso-core/src/inference.rs` | BCCH loadings, reorthogonalized QR, treatment residualization, nodewise and JM directions, bootstrap | Rank and score checks, shared multipliers, deterministic target order |
| `crates/hdmlasso-cli/src/main.rs` | LIBSVM and side files to CSV | One-based external IDs, row and column dimensions |
| `benchmarks/{kernel.rs,reference.c,check.py}` | Independent in-process timers and numerical comparisons | Same input digest, sweep count, coefficient tolerance and quantized checksum |

## Verification receipt

`scripts/verify.sh` passed locally on Apple M4 with Rust 1.101.0 and Apple Clang 21.0.0. No hosted workflows are used.

- Formatting and Clippy passed with warnings denied. Nine release integration tests passed in `crates/hdmlasso-core/tests/methods.rs`.
- Closed-form orthogonal and block solutions exercise all penalties. A correlated two-column case forces KKT reentry. Screened and unrestricted convex paths agree across four families. Nonconvex tests check descent along decreasing penalties.
- Inference tests check cluster loading and sandwich scaling, treatment identification, nodewise and JM normalization, a 32 × 431 sparse design and reproducible one- versus three-thread bands.
- SciPy BFGS ridge comparisons passed for all four losses within 5e−7. The Cox check uses tied category order on Adult records solely to test the risk-set calculation. NumPy recomputed the selected treatment regression and HC0 error within 1e−10. Independent SciPy split-variable Lasso fits reproduced nodewise estimates and errors within 1e−6.
- All 27 timed fits matched the [recorded checksum](../benchmarks/results.json). Timing excludes data conversion. The C reader expects little-endian input on a little-endian host.

These checks cover numerical behavior. They do not measure repeated-sample coverage or certify equivalence to every package default.
