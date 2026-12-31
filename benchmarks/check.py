"""Run after building the native timers. No data download or replication."""

import datetime
import gzip
import hashlib
import json
import os
import platform
import shutil
import statistics
import subprocess
import time
from pathlib import Path

import numpy as np
import scipy
import sklearn
import statsmodels
from scipy import sparse
from sklearn.linear_model import ElasticNet
from validate import validate


def output(*cmd):
    return subprocess.check_output(cmd, text=True).strip()


def digest(data):
    return hashlib.sha256(data).hexdigest()


panel = Path("data/ff49_daily_2000_2026.csv.gz")
sipp = Path("data/sipp1991_401k.csv")
checksums = {str(f): digest(f.read_bytes()) for f in (panel, sipp)}
checksums["unpacked_panel"] = digest(gzip.decompress(panel.read_bytes()))
for checksum in checksums.values():
    if checksum not in Path("data/MANIFEST.md").read_text():
        raise ValueError("unrecognized data digest")

# Stack industries in blocks, lagged own and equal-weight portfolio signals.
raw = np.loadtxt(panel, skiprows=1, delimiter=",")
assert raw.shape == (6748, 50) and np.all(np.diff(raw[:, 0]) > 0)
returns = raw[:, 1:] * 100
market = returns.mean(axis=1)


def signals(series):
    windows = np.lib.stride_tricks.sliding_window_view(series, 21)[:-1]
    return np.column_stack(
        [windows[:, -k] for k in (1, 2, 5, 10, 21)]
        + [windows[:, -5:].mean(axis=1), windows.mean(axis=1), windows.std(axis=1)]
    )


common = signals(market)


def block(series):
    a = np.column_stack([signals(series), common])
    return (a - a.mean(axis=0)) / a.std(axis=0)


X = sparse.block_diag(
    [sparse.csc_matrix(block(col)) for col in returns.T], format="csc"
)
X.sort_indices()
y = returns[21:].T.flatten()
n, p = X.shape
binary = "target/panel.csc"
with open(binary, "wb") as f:
    np.concatenate(([n, p], X.indptr, X.indices)).astype("<u4").tofile(f)
    X.data.astype("<f8").tofile(f)
    y.astype("<f8").tofile(f)


def native(*cmd, parallel=False):
    for line in output(*cmd, binary, *(["blocks"] if parallel else [])).splitlines():
        sec, it, b = line.split(" ", 2)
        yield float(sec), int(it), np.array(json.loads(b))


def python_runs():
    model = ElasticNet(
        alpha=0.0006,
        l1_ratio=0.25,
        fit_intercept=False,
        max_iter=20000,
        tol=1e-12,
        selection="cyclic",
        copy_X=False,
    )
    for i in range(10):
        start = time.perf_counter()
        model.fit(X, y)
        sec = time.perf_counter() - start
        if i:
            yield sec, model.n_iter_, model.coef_.copy()


engines = {
    "rust": native("target/release/kernel"),
    "rust_blocks": native("target/release/kernel", parallel=True),
    "clang": native("target/reference"),
    "sklearn": python_runs(),
}
if shutil.which("Rscript"):
    engines["R"] = native("Rscript", "--vanilla", "benchmarks/reference.R")
runs = {}
for name, records in engines.items():
    times, errors, iterations = [], [], []
    for sec, it, b in records:
        if not runs and not times:
            ref = b.copy()
        assert b.shape == (p,) and np.isfinite(b).all() and sec > 0
        errors.append(float(np.max(np.abs(b - ref))))
        assert errors[-1] <= 1e-10, (name, errors[-1])
        checksum = digest(np.rint(b * 1e8).astype("<i8").tobytes())
        if not runs and not times:
            expected = checksum
        assert checksum == expected
        times.append(sec * 1000)
        iterations.append(int(it))
    assert len(times) == 9 and len(set(iterations)) == 1
    runs[name] = {
        "ms": times,
        "median_ms": statistics.median(times),
        "iterations": iterations[0],
        "max_abs_error": max(errors),
        "sha256": checksum,
    }
    print(name, runs[name]["median_ms"], iterations[0], max(errors), flush=True)

assert runs["rust"]["iterations"] == runs["clang"]["iterations"]
if "R" in runs:
    assert runs["R"]["iterations"] == runs["rust"]["iterations"]
empirical, errors = validate()
residual = y - X @ ref
gradient = X.T @ residual / n - 0.00045 * ref
kkt = np.where(
    ref == 0,
    np.maximum(abs(gradient) - 0.00015, 0),
    abs(gradient - 0.00015 * np.sign(ref)),
)
assert max(kkt) < 1e-10
for record in runs.values():
    record["relative_to_serial"] = record["median_ms"] / runs["rust"]["median_ms"]
    record["relative_to_blocks"] = (
        record["median_ms"] / runs["rust_blocks"]["median_ms"]
    )

darwin = platform.system() == "Darwin"
result = {
    "recorded_utc": datetime.datetime.now(datetime.UTC).isoformat(),
    "host": platform.platform(),
    "cpu": output("sysctl", "-n", "machdep.cpu.brand_string")
    if darwin
    else platform.processor(),
    "logical_cpus": os.cpu_count(),
    "physical_cpus": int(output("sysctl", "-n", "hw.physicalcpu")) if darwin else None,
    "memory_bytes": os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"),
    "rustc": output("rustc", "-V"),
    "rustflags": os.getenv("RUSTFLAGS"),
    "clang": output("clang", "--version").splitlines()[0],
    "cflags": os.environ["CFLAGS"],
    "python": platform.python_version(),
    "numpy": np.__version__,
    "scipy": scipy.__version__,
    "sklearn": sklearn.__version__,
    "statsmodels": statsmodels.__version__,
    "R": output("Rscript", "--version") if "R" in runs else None,
    "input_sha256": checksums,
    "csc_sha256": digest(Path(binary).read_bytes()),
    "dataset": "FF49 daily, 21 days of history, industry-specific lag signals",
    "n": n,
    "p": p,
    "nnz": X.nnz,
    "nonzero_coefficients": int(np.count_nonzero(ref)),
    "max_kkt_error": float(max(kkt)),
    "rmse": float(np.sqrt(np.mean(residual**2))),
    "loss": "Gaussian, no intercept",
    "alpha": 0.25,
    "penalty": 0.0006,
    "tolerance": 1e-12,
    "warmups": 1,
    "timed_fits": 9,
    "block_threads_cap": 8,
    "checksum": "SHA256 of little-endian int64 round(beta * 1e8)",
    "comparison": "Maximum absolute coefficient error vs first serial Rust fit, before rounding",
    "runs": runs,
    "sipp": empirical,
    "validation_max_abs_error": errors,
}
Path("target/results.json").write_text(
    json.dumps(result, indent=2, allow_nan=False) + "\n"
)
