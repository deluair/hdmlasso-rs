"""Independent SIPP checks, outside the timed kernels."""

import os
import subprocess
from fractions import Fraction
from pathlib import Path

import numpy as np
import statsmodels.api as sm
from scipy import optimize, special
from sklearn.linear_model import Lasso

CLI = "target/release/hdmlasso"
SIPP = "data/sipp1991_401k.csv"
FIELDS = ["age", "inc", "fsize", "educ", "db", "marr", "twoearn", "pira", "hown"]


def cli(*args, text=None):
    result = subprocess.run(
        [CLI, *args],
        check=False,
        text=True,
        input=text,
        capture_output=True,
        env=dict(os.environ, HDMLASSO_TOL="1e-12"),
    )
    if result.returncode:
        raise RuntimeError(result.stderr)
    return result.stdout.splitlines()[1:]


def libsvm(x, y):
    return "".join(
        str(t) + " " + " ".join(f"{j + 1}:{v}" for j, v in enumerate(row)) + "\n"
        for t, row in zip(y, x)
    )


def compare(family, a, outcome, times=None):
    arg = family
    if times is not None:
        np.savetxt("target/times", times)
        arg += ":target/times"
    line = cli(arg, "ridge", "0.12", text=libsvm(a, outcome))[0]
    coef = np.fromstring(line, sep=",")[1:]
    if times is None:
        a = np.column_stack((np.ones(len(a)), a))
    else:
        coef = coef[1:]
        ends = np.searchsorted(-times, -times, side="right") - 1

    def gradient(b):
        t = a @ b
        if family == "binomial":
            grad = special.expit(t) - outcome
        elif family == "poisson":
            grad = np.exp(t) - outcome
        elif family == "cox":
            risk = np.exp(t).cumsum()[ends]
            grad = (
                np.exp(t)
                * np.bincount(ends, weights=outcome / risk, minlength=len(t))[
                    ::-1
                ].cumsum()[::-1]
                - outcome
            )
        else:
            grad = t - outcome
        reg = 0.12 * b
        if times is None:
            reg[0] = 0
        return a.T @ grad / len(t) + reg

    result = optimize.root(gradient, np.zeros_like(coef), tol=1e-12)
    assert np.max(np.abs(gradient(result.x))) < 1e-11
    return float(np.max(np.abs(coef - result.x)))


def rigorous_support(x, y):
    # Weighted Lasso by rescaling columns. Recompute post-OLS residuals until
    # support repeats, independently of the Rust loading update.
    x = x - x.mean(axis=0)
    y = y - y.mean()
    penalty = -1.1 * special.ndtri(0.1 / (2 * x.shape[1])) / np.sqrt(len(y))
    residual = y
    previous = None
    for _ in range(100):
        psi = np.sqrt(np.mean((x * residual[:, None]) ** 2, axis=0))
        b = Lasso(alpha=penalty, fit_intercept=False, tol=1e-13).fit(x / psi, y).coef_
        ids = np.flatnonzero(b)
        if np.array_equal(previous, ids):
            return ids
        previous = ids
        a = x[:, ids]
        residual = y - a @ np.linalg.lstsq(a, y, rcond=None)[0]
    raise ValueError("unstable reference support")


def exact_treatment(design, y):
    # This particular survey export contains integral amounts. Accumulate
    # integer cross products with Python ints, then eliminate over rationals.
    data = np.column_stack([design, y])
    assert np.array_equal(data, np.rint(data))
    a = data.astype(np.int64).astype(object)
    system = np.vectorize(Fraction, otypes=[object])((a.T @ a)[:-1])
    for i in range(len(system)):
        system[i] /= system[i, i]
        for j in range(len(system)):
            if i != j:
                system[j] -= system[i] * system[j, i]
    return float(system[1, -1])


def validate():
    data = np.genfromtxt(SIPP, delimiter=",", names=True)
    x = np.column_stack([data[f] for f in FIELDS])
    d, y = data["e401"], data["net_tfa"]
    assert x.shape == (9915, 9) and np.isfinite(x).all()
    ids = np.union1d(rigorous_support(x, y), rigorous_support(x, d))
    z = (x - x.mean(axis=0)) / x.std(axis=0)
    design = np.column_stack([np.ones(len(d)), d, z[:, ids]])
    exact = exact_treatment(np.column_stack([np.ones(len(d)), d, x[:, ids]]), y)
    model = sm.OLS(y, design).fit()
    empirical = {
        "n": len(y),
        "eligible": int(d.sum()),
        "mean_assets": float(y.mean()),
        "raw_difference": float(y[d == 1].mean() - y[d == 0].mean()),
        "selected": [FIELDS[i] for i in ids],
        "rank": int(model.model.rank),
        "max_leverage": float(model.get_influence().hat_matrix_diag.max()),
        "se": {},
    }
    errors = {}
    for cov in ["hc0", "hc1", "hc2", "hc3", "hac:4"]:
        line = cli(
            "--table", SIPP, "net_tfa", ",".join(FIELDS), "pdslasso", "e401", "-", cov
        )[0]
        estimate, se, selected = line.split(",")
        assert [int(j) - 1 for j in selected.split()] == list(ids)
        empirical["estimate"] = float(estimate)
        empirical["se"][cov] = float(se)
        robust = (
            model.get_robustcov_results(cov_type="HAC", maxlags=4, use_correction=False)
            if cov == "hac:4"
            else model.get_robustcov_results(cov_type=cov.upper())
        )
        empirical["statsmodels_pinv_difference"] = float(
            abs(model.params[1] - float(estimate))
        )
        empirical["exact_treatment"] = exact
        errors["exact_pds"] = abs(float(estimate) - exact)
        errors[cov] = float(abs(float(se) - robust.bse[1]))

    # Age creates ties only for numerical verification of the Breslow score.
    sample = np.linspace(0, len(d) - 1, 512, dtype=int)
    a = z[sample, 1:]
    for family in ["gaussian", "binomial", "poisson"]:
        outcome = data["fsize"] if family == "poisson" else d
        errors[family] = compare(family, a, outcome[sample])
    times = data["age"][sample]
    order = np.argsort(-times)
    errors["cox"] = compare("cox", a[order], d[sample][order], times[order])

    # Independent pilot and leave-one-feature-out nodewise regressions.
    text = libsvm(z, d)
    out = np.array(
        [
            np.fromstring(line, sep=",")
            for line in cli("debias", "0.01,0.01,99", "-", text=text)
        ]
    )

    def fit(features, response):
        return (
            Lasso(alpha=0.01, tol=1e-13, fit_intercept=False)
            .fit(features, response)
            .coef_
        )

    yc = d - d.mean()
    pilot = fit(z, yc)
    scores = np.empty_like(z)
    for j, col in enumerate(z.T):
        other = np.delete(z, j, axis=1)
        v = col - other @ fit(other, col)
        scores[:, j] = v * (yc - z @ pilot) / np.mean(v * col)
    errors["nodewise"] = float(
        np.max(
            np.abs(
                out[:, 1:3]
                - np.column_stack(
                    [pilot + scores.mean(axis=0), scores.std(axis=0) / np.sqrt(len(d))]
                )
            )
        )
    )
    # Small, deliberately artificial clusters for direct observation-space
    # verification of the CR2 / CR3 adjustments. No clustering claim for SIPP.
    subset = np.linspace(0, len(d) - 1, 600, dtype=int)
    g = np.arange(len(subset)) // 12
    np.savetxt("target/clusters", g, fmt="%d")
    np.savetxt("target/d", d[subset])
    yc = y[subset] / 1000
    text = libsvm(z[subset], yc)
    for cov in ["cr0", "crv1", "crv2", "crv3"]:
        effect, se, support = cli(
            "pdslasso", "target/d", "target/clusters", cov, text=text
        )[0].split(",")
        controls = z[subset][:, [int(j) - 1 for j in support.split()]]
        a = np.column_stack([d[subset], np.ones(len(g)), controls])
        inv = np.linalg.pinv(a)
        b = inv @ yc
        e = yc - a @ b
        meat = 0.0
        for unit in np.unique(g):
            mask = g == unit
            adj = e[mask]
            if cov in ("crv2", "crv3"):
                vals, vec = np.linalg.eigh(np.eye(mask.sum()) - a[mask] @ inv[:, mask])
                power = -0.5 if cov == "crv2" else -1.0
                adj = vec @ ((vec.T @ adj) * vals**power)
            meat += (inv[0, mask] @ adj) ** 2
        count = len(np.unique(g))
        if cov == "crv1":
            meat *= count / (count - 1) * (len(g) - 1) / (len(g) - a.shape[1])
        if cov == "crv3":
            meat *= (count - 1) / count
        errors[cov] = float(
            max(abs(b[0] - float(effect)), abs(np.sqrt(meat) - float(se)))
        )
    # JSON and CSV projections must use exactly the same cases, including d.
    Path("target/projection.json").write_text(
        '[{"x":1,"y":2},{"x":null,"y":0},{"x":3,"y":4}]'
    )
    Path("target/projection.csv").write_text("x,y\n1,2\nNaN,0\n3,4\n")

    def project(ext):
        return cli(
            "--table", "target/projection." + ext, "y", "x", "gaussian", "ridge", "1"
        )

    assert project("csv") == project("json")
    print("SIPP validation", errors, flush=True)
    assert all(v <= 1e-10 for v in errors.values())
    return empirical, errors


if __name__ == "__main__":
    print(validate())
