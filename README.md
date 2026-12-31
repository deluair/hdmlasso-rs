# hdmlasso-rs

Sparse regularization paths and linear post-selection inference in Rust. The library accepts canonical compressed sparse columns (CSC). The CLI reads CSV, JSON or LIBSVM and writes CSV.

## 401(k) eligibility and financial assets

In the 1991 SIPP sample, the raw gap in net financial assets between eligible and ineligible households shrinks substantially after adjustment. The treatment is **eligibility** (`e401`). The outcome is `net_tfa` in dollars. Double selection uses nine candidate controls and the union of the two selected supports.

<!-- sipp -->
| 1991 SIPP, unweighted | Result |
|---|---:|
| Eligible / complete records | 3,682 / 9,915 |
| Mean net financial assets | $18,051.53 |
| Eligible minus ineligible, raw | $19,559.34 |
| Post-double-selection coefficient | $5,901.35 |
| HC0 standard error | $1,524.54 |
| HC1 standard error | $1,525.31 |
| HC2 standard error | $1,527.78 |
| HC3 standard error | $1,531.04 |

Selected controls were `age`, `inc`, `fsize`, `educ`, `db`, `twoearn`, `pira`, `hown`. The final rank was 10 and maximum leverage was 0.01256.

The coefficient differs from an exact rational refit by 9.09e-13 dollars and from statsmodels' floating-point pseudoinverse by 1.15e-10 dollars.
<!-- /sipp -->

The sample is observational. This specification illustrates a conditional association. A causal interpretation would require, among other assumptions, valid pretreatment controls, overlap and conditional exogeneity. The estimates use no survey weights or survey design corrections.

### Reproduce the fit

Use stable Rust 1.88 or newer and Cargo. Run from the repository root.

```sh
cargo build --release --bin hdmlasso
X=age,inc,fsize,educ,db,marr,twoearn,pira,hown
target/release/hdmlasso --table data/sipp1991_401k.csv net_tfa "$X" pdslasso e401 - hc3
target/release/hdmlasso --table data/sipp1991_401k.csv e401 "$X" rlasso - -
target/release/hdmlasso --table data/sipp1991_401k.csv e401 db,marr,twoearn,hown binomial elastic:0.5 0.05,0.02,0.01
```

Use `--table FILE Y X1,X2,...` with a headered CSV or a `.json` array of objects. Supply treatment, cluster and Cox time **column names** in table mode. Fields must be distinct and numeric. The reader drops a row if any requested value is blank, `.`, NA, N/A, NaN, null or absent in JSON. Use JSON null or the string "NaN" for missing numbers. Malformed numbers and infinities fail. Counts, rank, maximum leverage and residual treatment sum of squares go to stderr where applicable. Output feature numbers start at one in input order.

For LIBSVM, use one response followed by whitespace-separated `index:value` entries with unique one-based indices. Omitted entries are zero. Treatment, cluster and time arguments are whitespace-separated files in observation order. Use `-` for independent observations. Group IDs and adaptive weights always come from files with one value per feature.

```sh
target/release/hdmlasso gaussian elastic:0.25 0.2,0.1,0.08 < input.libsvm
target/release/hdmlasso pdslasso treatment.txt clusters.txt crv2 < input.libsvm
target/release/hdmlasso debias 0.01,0.02,999 - < input.libsvm
target/release/hdmlasso debias 0.01,jm:0.1,999 - < input.libsvm
```

### Rust API

Add `hdmlasso-core = { git = "https://github.com/deluair/hdmlasso-rs" }` under dependencies. Rust indices start at zero. Construct a matrix with `Csc::new(n, pointers, rows, values)` using sorted unique rows per column, or use `Table::csv` / `Table::json` and `Csc::columns`.

```rust
use hdmlasso_core::*;

fn analyze(x: &Csc, y: &[f64], d: &[f64], cluster: &[usize], folds: &[usize])
    -> Result<(Effect, PartialEffect, Vec<Interval>)>
{
    let cfg = Rigorous::default();
    let effect = pdslasso_with(x, y, d, Some(cluster), cfg, Variance::Crv1)?;
    let partial = crossfit(x, y, d, folds, Some(cluster), cfg)?;
    let ci = debias(x, y, &[0, 1], Some(cluster), Inference {
        lambda: 0.02, precision: Precision::Nodewise(0.03),
        alpha: 0.05, draws: 999, seed: 42, threads: 4,
    })?;
    Ok((effect, partial, ci))
}
```

## Estimators and diagnostics

* **Paths.** Use `gaussian`, `binomial`, `poisson` or `cox:TIMES` followed by a penalty and positive nonincreasing λ values. Gaussian loss is half mean squared error. Cox uses right censoring, binary event indicators, descending times and Breslow ties. The unpenalized intercept is omitted for Cox. Features are used as supplied.
* **Penalties.** Use `lasso`, `ridge`, `elastic:α`, `adaptive:WEIGHTS`, `group:α:IDS`, `scad:3.7` or `mcp:3`. Elastic net adds λ[α‖β‖₁ + (1−α)‖β‖₂²/2]. Sparse group adds λ[α‖β‖₁ + (1−α)Σᵍ √|g| ‖βᵍ‖₂] for disjoint groups. Zero α gives group Lasso. `adaptive_weights` builds inverse-power weights from a pilot.
* **Optimization.** Warm starts, sequential strong rules and full inactive KKT scans govern the working set. Gaussian updates maintain residuals. Other families use quadratic sweeps with objective backtracking. SCAD and MCP compare feasible stationary points and knots. `Fit` reports sweeps, screened groups, reentries, objective and largest block stationarity residual. The stopping tolerance is maximum absolute update, default 1e−8, configurable for CLI paths with `HDMLASSO_TOL`. Inspect stationarity on poorly scaled inputs. Nonconvex fits can be local.
* **Rigorous selection.** For residuals e and independent units g, BCCH-style loadings satisfy ψⱼ² = Σᵍ[Σᵢ∈ᵍ(xᵢⱼ − x̄ⱼ)eᵢ]²/n. The penalty is c Φ⁻¹(1 − γ/(2p)) Σⱼ ψⱼ|βⱼ|/√n. Defaults use c = 1.1, γ = 0.1 and iterative post-OLS residuals. Refit uses pivoted Householder QR of centered, unit-norm columns with a 1e−10 pivot cutoff. Aliased controls drop out of the projection. Saturation and unidentified treatment return errors.
* **Partialling out.** `crossfit` trains both rigorous nuisance fits on the complement of each caller-assigned fold and regresses held-out outcome residuals on held-out treatment residuals through the origin. It returns both residual vectors and HC0 or CR0 score uncertainty. Assign whole clusters to folds.
* **Debiasing.** Nodewise Lasso normalizes centered residual directions by their target cross-product. With S = XᵀX/n for centered X, `Precision::Jm(μ)` solves the dual of minimum mᵀSm subject to ‖Sm − eⱼ‖∞ ≤ μ. The correction is (Xm)ᵀr/n. Parallel workers share Gaussian multipliers across targets for simultaneous max-|t| bands and return sparse precision directions. The CLI uses all targets, 95% intervals and seed 42. Zero draws skip bands.

### PDS covariance conventions

Append one option after the cluster argument. `treatment_refit` exposes the same estimators for a fixed control set. Let k be the effective rank including intercept and treatment, G the cluster count and H the full hat matrix.

| Option | Definition |
|---|---|
| `hc0` (independent default), `hc1` | Raw sandwich, or variance multiplied by n/(n−k) |
| `hc2`, `hc3` | Divide residuals by √(1−hᵢ) or 1−hᵢ |
| `cr0` (cluster default), `crv1` | Sum scores within clusters, optionally multiply variance by G/(G−1) × (n−1)/(n−k) |
| `crv2`, `crv3` | Apply (I−Hgg) to the power −½ or −1 to each cluster residual vector. CRV3 also multiplies variance by (G−1)/G |
| `hac:L` | Bartlett weights through lag L in row order, no finite-sample correction |
| `bootstrap:B` | Sample SD of B Gaussian multiplier perturbations of observation or cluster scores, seed 42, support fixed |

Cluster corrections use a rank-sized eigensystem and reject singular leverage blocks. HAC requires meaningful ordering. Cluster and HAC options adjust uncertainty under different dependence assumptions. HAC does not change selection loadings. Inference requires approximate sparsity and appropriate error and design conditions. Few clusters, weak identification and unstable precision fits can invalidate intervals.

## Same-host elastic-net benchmark

<!-- timings -->
Apple M4, 10 cores. 329,623 rows × 784 columns, 5,273,968 nonzeros. The fit retained 533 coefficients. Maximum absolute KKT violation was 1.67e-14.

| Engine | Median ms | Sweeps | Time / serial Rust | Time / block Rust | Max absolute Δβ |
|---|---:|---:|---:|---:|---:|
| Rust serial | 174.679 | 170 | 1.00× | 9.26× | 0 |
| Rust blocks (up to 8 workers) | 18.861 | 170 | 0.11× | 1.00× | 4.99e-12 |
| Clang C serial | 255.345 | 170 | 1.46× | 13.54× | 1.26e-15 |
| Python scikit-learn | 966.183 | 184 | 5.53× | 51.23× | 5.74e-12 |
| Base R | 4706.000 | 170 | 26.94× | 249.51× | 1.05e-15 |
<!-- /timings -->

[All nine timings per engine, versions, input hashes and validation errors](benchmarks/results.json) · [Data sources and vintage](data/MANIFEST.md)

The full 49-industry panel spans 2000-01-03 to 2026-10-30. Each row predicts one daily return in percentage points using the previous 21 trading days. Each industry has separate slopes on own and equal-weight portfolio returns at lags 1, 2, 5, 10 and 21, five- and 21-day means and 21-day volatility. Standardization uses the full history within each industry. This is an in-sample computational workload, with no out-of-sample trading claim.

Every engine fits a Gaussian elastic net with α = 0.25, λ = 0.0006, zero initialization and no intercept. One warmup precedes nine in-process fits. Compilation, startup, input conversion and output are outside timing. The serial Rust, Clang and base R loops use cyclic sweeps without screening and stop at maximum coefficient change ≤ 1e−12. Scikit-learn uses its compiled sparse `ElasticNet.fit` with cyclic selection and its own dual-gap check at `tol=1e-12`. R uses a base R implementation because glmnet was unavailable. No Stata timing is claimed.

Serial Rust and Clang use native CPU targeting and contiguous CSC fast paths. `block_elastic_net` additionally merges overlapping column row ranges, solves independent ranges on scoped threads with global normalization and stops each block separately. Its sweep count is the maximum across blocks. This advantage depends on separability. Compare the serial rows for single-thread performance. Timings do not establish speed for general overlapping designs, inference or other families.

Each coefficient is compared before rounding against the first serial Rust fit with a 1e−10 absolute limit. A separate SHA-256 check uses little-endian signed 64-bit integers after rounding β × 10⁸. See the [codebase ledger](docs/CODEBASE_LEDGER.md) for independent checks.

## Local verification

Run `./scripts/verify.sh` with Cargo, rustfmt, Clippy, Clang, Python 3.11+ with NumPy, SciPy, statsmodels and scikit-learn, and optionally Rscript. Set `PYTHON` to override the default `/tmp/sota-venv/bin/python` or `python3`. The script writes `target/results.json`. Use `./scripts/verify.sh --record` to refresh the committed snapshot and these tables. Both datasets are included. Verification is local only.

MIT licensed code.
