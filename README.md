# hdmlasso-rs

Sparse regularization paths and post-selection inference in Rust. The core uses canonical compressed sparse columns (CSC), safe Rust and the standard library. The CLI reads LIBSVM rows from stdin and writes CSV.

## Quick start

Build with stable Rust 1.88 or newer. Feature IDs in the CLI start at one. Use one response followed by whitespace-separated `index:value` entries per row. Omitted entries are zero.

```sh
cargo build --release --bin hdmlasso
target/release/hdmlasso gaussian elastic:0.25 0.2,0.1,0.08 < data.libsvm
target/release/hdmlasso binomial lasso 0.1,0.05 < binary.libsvm
target/release/hdmlasso rlasso - - < data.libsvm
target/release/hdmlasso pdslasso treatment.txt clusters.txt < data.libsvm
target/release/hdmlasso debias 0.01,0.02,999 - < data.libsvm
```

Path families are `gaussian`, `binomial`, `poisson` and `cox:times.txt`. Supply binary labels for logistic regression and event indicators for Cox, sorted by descending follow-up time. Penalties are `lasso`, `ridge`, `elastic:α`, `group:α:ids.txt`, `adaptive:weights.txt`, `scad:3.7` and `mcp:3`. Group IDs and adaptive weights have one entry per column. Other side files have one entry per observation. All use whitespace separators.

Inference commands accept a cluster file or `-` for independent observations. The treatment is separate from the controls. The debias arguments are pilot λ, nodewise λ and bootstrap draws. The CLI reports 95% intervals for every column with seed 42. Use zero draws to skip simultaneous bands.

### Rust API

Add `hdmlasso-core = { git = "https://github.com/deluair/hdmlasso-rs" }` to the dependencies section. Library indices start at zero. Construct a matrix with `Csc::new(n, pointers, rows, values)` using sorted unique rows per column.

```rust
use hdmlasso_core::*;

fn analyze(x: &Csc, y: &[f64], d: &[f64], cluster: &[usize])
    -> Result<(Vec<Fit>, Effect, Vec<Interval>)>
{
    let fits = path(x, y, Family::Gaussian, Penalty::ElasticNet(0.8),
                    &[0.1, 0.05, 0.02], Options::default())?;
    let effect = pdslasso(x, y, d, Some(cluster), Rigorous::default())?;
    let ci = debias(x, y, &[0, 1], Some(cluster), Inference {
        lambda: 0.02, precision: Precision::Nodewise(0.03),
        alpha: 0.05, draws: 999, seed: 42, threads: 4,
    })?;
    Ok((fits, effect, ci))
}
```

## Estimators

* **Paths.** Minimize mean loss plus penalty over positive, nonincreasing λ. Gaussian loss is half squared error. Other losses use logistic, log-link Poisson or Breslow Cox partial likelihood. The intercept is unpenalized and omitted for Cox. Elastic net uses λ[α‖β‖₁ + (1−α)‖β‖₂²/2]. Sparse group uses λ[α‖β‖₁ + (1−α)Σᵍ √|g| ‖βᵍ‖₂] for disjoint groups. Set α to zero for group Lasso. `adaptive_weights` builds inverse-power weights from a pilot fit.
* **Optimization.** Warm starts and sequential strong rules use the preceding score and the threshold 2λ − λ_previous for Lasso. Each converged working set gets a full inactive KKT scan. Gaussian updates maintain residuals in place. Other families use quadratic sweeps and objective backtracking. Group updates use a trace bound, scalar soft thresholding and block shrinkage. SCAD and MCP compare feasible stationary points and knots of the piecewise quadratic coordinate objective.
* **Rigorous selection.** For residuals e and independent units g, BCCH-style loadings satisfy ψⱼ² = Σᵍ[Σᵢ∈ᵍ(xᵢⱼ − x̄ⱼ)eᵢ]²/n. The weighted Lasso penalty is c Φ⁻¹(1 − γ/(2p)) Σⱼ ψⱼ|βⱼ|/√n. Defaults use c = 1.1, γ = 0.1 and iterative post-OLS residuals. Double selection unions the outcome and treatment supports, residualizes both against the union and returns an HC0 or one-way CR0 treatment standard error.
* **Debiasing.** For centered design X and S = XᵀX/n, nodewise Lasso normalizes residuals by their sample cross-product with the target. Alternatively, `Precision::Jm(μ)` minimizes mᵀSm subject to ‖Sm − eⱼ‖∞ ≤ μ via its dual. Each estimate adds (Xm)ᵀr/n to the pilot coefficient. Centered unit scores give sandwich errors. Shared Gaussian multipliers yield the empirical quantile of the maximum absolute studentized score. Target workers return sparse precision directions without constructing a dense Gram matrix.

## Measured performance

[Raw timings, checksums and toolchain](benchmarks/results.json) on Apple M4, macOS arm64. LIBSVM Adult a9a has 32,561 rows, 123 columns and 451,592 nonzeros. Each fit uses Gaussian elastic net, α = 0.25, λ = 0.08, no intercept or screening, and a maximum coefficient change of 1e−9. All implementations took 148 sweeps.

| Implementation | Median of 9 fits | Time / Rust time |
|---|---:|---:|
| Rust release | 37.29 ms | 1.00× |
| Clang -O3 | 53.28 ms | 1.43× |
| Python with NumPy and SciPy CSC | 218.38 ms | 5.86× |

One warmup precedes nine in-process timings per implementation. Parsing, process launch and compilation are excluded. Every coefficient agrees to absolute tolerance 1e−11. The exact SHA-256 checksum covers all coefficients rounded to 1e−9 and encoded as little-endian signed 64-bit integers. This benchmark measures one binary-feature kernel. It does not establish inference speed or scaling at thousands of columns.

Run `scripts/verify.sh` with Cargo, rustfmt, Clippy, Clang, curl, Python, NumPy and SciPy. It downloads the [LIBSVM a9a training file](https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/binary/a9a) once, checks its digest, runs release tests and parity checks, regenerates results and rejects hosted workflows. See the [codebase ledger](docs/CODEBASE_LEDGER.md).

## Scope and assumptions

Supply scaled features and tuning parameters appropriate for the design. Paths retain dense coefficient vectors. Cox supports right censoring and Breslow ties. Nonconvex paths can depend on initialization and can converge to local solutions. The solver reports errors on exhausted iterations, including unstable rigorous loadings and infeasible or unconverged JM directions.

Inference is for linear models. Double selection assumes an identified scalar treatment, approximate sparsity and appropriate exogeneity. Debiased intervals require suitable design, precision approximation and error conditions. Cluster inference needs many independent clusters. Small samples, weak overlap, dense nuisance functions or poor tuning can invalidate coverage. The implementation does not establish causal identification or provide finite-sample coverage guarantees.

MIT licensed.
