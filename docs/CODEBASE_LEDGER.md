# Codebase ledger

## Scope of the upgrade

The original path engine already supported four likelihoods, scalar and grouped penalties, strong-rule screening and KKT reentry. Its benchmark downloaded a single binary-feature Adult design, timed one elastic-net fit without an intercept and used a Python coordinate loop. Inference rejected aliased refits, offered only HC0 and CR0 for PDS, and required aligned side files. The current snapshot replaces that workload with two local empirical exports and adds the following components.

| Path | Responsibility and checks |
|---|---|
| `data/MANIFEST.md` | Source snapshots, shape, dates and compressed and uncompressed SHA-256 digests |
| `crates/hdmlasso-core/src/lib.rs` | Canonical CSC, sparse and contiguous products, binary fast path, prediction. Strict row order makes the contiguous-span test exact |
| `src/table.rs` in core | Numeric complete-case projection of CSV and JSON records. Detects duplicate requested fields, missing columns and malformed numeric cells |
| `src/path.rs` in core | Family scores, active groups, warm starts, exact coordinate knots, backtracking and final stationarity diagnostics. Gaussian fits avoid allocating likelihood predictors and unscreened initial score scans |
| `src/blocks.rs` in core | Merges overlapping row spans, preserves within-block column order and schedules disjoint Gaussian fits on scoped workers. Reconstructs global objective and KKT errors including uncovered rows |
| `src/inference.rs` in core | BCCH score loadings, equilibrated pivoted QR, double selection, cross-fitting, PDS covariance options, nodewise and JM precision directions and shared Gaussian multipliers |
| `crates/hdmlasso-cli/src/main.rs` | LIBSVM or projected tables, one-based result IDs, role-specific columns and side files, covariance options and diagnostics |
| `benchmarks/check.py` | Validates input hashes, constructs the lag panel in industry-major order, runs timers, tests every coefficient and quantized digest and writes the local JSON receipt |
| `benchmarks/kernel.rs`, `reference.c`, `reference.R` | In-process cold fits after one warmup. The shared little-endian fixture contains u32 n, p, p+1 pointers and row indices, then f64 values and responses. The C timer expects a trusted fixture on a little-endian host |
| `benchmarks/validate.py` | Independent SciPy, NumPy, scikit-learn, statsmodels and rational-arithmetic checks on SIPP |
| `benchmarks/report.py` | Regenerates both measured README sections from the committed JSON |
| `scripts/verify.sh` | Local formatting, Clippy, release tests, native builds, empirical comparisons and repository hygiene. No hosted CI |

## Verification receipt

The [recorded run](../benchmarks/results.json) includes the host, compiler flags, package versions, nine samples per engine, medians, ratios and absolute discrepancies. The same release profile uses optimization level 3, fat LTO and one codegen unit. Timed fits exclude parsing, process creation and output. Python includes estimator validation and its dual-gap check. Block Rust includes partitioning, worker creation, joins and final diagnostics.

* Fourteen integration tests cover analytic thresholds, block shrinkage, nonconvex descent, a forced KKT reentry, screened versus full paths, cluster loading scaling, deterministic inference, 32 × 431 nodewise estimation, fold isolation, aliases, leverage failures, bootstrap variability, incomplete observations and serial versus block solutions.
* On SIPP, independent weighted scikit-learn fits reconstruct both supports. Integer cross-products and Python fractions give an exact rational reference for the identified full-rank treatment coefficient. The statsmodels pseudoinverse discrepancy is recorded separately because floating-point refits can differ by more than 1e−10 dollars. HC0–HC3 and Bartlett lag-four standard errors use statsmodels as the reference. The row-order HAC check has no time-series interpretation.
* The CR0 and CRV1–CRV3 checks partition 600 observed records into 50 groups of 12 solely to test the formulas. NumPy explicitly forms observation-space leverage blocks. Rust uses the smaller rank-space correction. The Cox check uses age to create tied risk sets for a numerical score test. No survival outcome is inferred.
* SciPy solves the ridge score equations for all four families. Independent scikit-learn leave-one-feature-out fits reconstruct nodewise estimates and errors. The coefficient, sandwich and score checks use a 1e−10 absolute threshold against their specified references.
* All 45 timed panel fits share the quantized coefficient digest. Maximum pre-rounding error against serial Rust was below 6e−12. The two serial native implementations and base R completed 170 sweeps. The block solver reports the maximum sweeps across components.

## Remaining limits

The benchmark benefits from disjoint industry designs and does not measure the full path or inference runtime. Base R is a transparent implementation of the cyclic updates. No glmnet, hdm or Stata runtime was measured. JSON arrays and projected numeric columns are held in memory. QR materializes only the selected control design, which can still be expensive for dense selections. Large overlapping row spans can reduce parallelism to a single block.

PDS uncertainty conditions on a fixed refit for score resampling. The library supports one treatment, one-way clusters and user-assigned folds. It does not implement survey weighting, IV estimation, automatic tuning or repeated-sample coverage certification. Strong rules are heuristic and inactive violations are rechecked. Stationarity alone does not establish global optimality for SCAD or MCP.
