"""Run from workspace root after building both binaries."""
import hashlib
import json
import platform
import statistics
import subprocess
import time
from pathlib import Path

import numpy as np
import scipy
from scipy import sparse, optimize, special

def output(*cmd):
    return subprocess.check_output(cmd, text=True).strip()

data = Path("target/a9a")
if hashlib.sha256(data.read_bytes()).hexdigest() != "f5d5ffd8d865ff41328e7ee043e4b020816914ff6843ff15b98905ddbedce906":
    raise ValueError("unexpected a9a digest")
labels, rows, cols = [], [], []
for i, line in enumerate(data.read_text().splitlines()):
    label, *features = line.split()
    labels.append(float(label))
    for pair in features:
        j, value = pair.split(":")
        assert float(value) == 1
        rows.append(i)
        cols.append(int(j)-1)
y = np.array(labels)
X = sparse.csc_matrix((np.ones(len(rows)), (rows, cols)))
n, p = X.shape
assert X.nnz == len(rows)
binary = "target/a9a.csc"
np.concatenate(([n,p], X.indptr, X.indices, y > 0)).astype("<u4").tofile(binary)
index = [X.indices[a:b] for a,b in zip(X.indptr, X.indptr[1:])]
h = np.maximum(np.diff(X.indptr)/n, 1e-14)

def fit():
    b = np.zeros(p)
    residual = y.copy()
    for iteration in range(1, 20001):
        delta = 0.
        for j, ix in enumerate(index):
            z = b[j]*h[j] + residual[ix].sum()/n
            next_b = np.copysign(max(abs(z)-.02, 0.), z)/(h[j]+.06)
            d = next_b-b[j]
            if d:
                residual[ix] -= d
            delta = max(delta, abs(d))
            b[j] = next_b
        if delta <= 1e-9:
            return iteration, b
    raise RuntimeError("no convergence")

def native(exe):
    for line in output(exe,binary).splitlines():
        sec, it, b = line.split(" ",2)
        yield float(sec), int(it), np.array(json.loads(b))

def python_runs():
    for i in range(10):
        start = time.perf_counter()
        it,b = fit()
        sec = time.perf_counter()-start
        if i:
            yield sec,it,b

runs = {}
checksum = None
for name, records in [("rust",native("target/release/kernel")),("clang",native("target/reference")),("python",python_runs())]:
    times = []
    for sec,it,b in records:
        digest = hashlib.sha256(np.rint(b*1e9).astype("<i8").tobytes()).hexdigest()
        if checksum is None:
            checksum, ref, iterations = digest,b,it
        np.testing.assert_allclose(b,ref,rtol=0,atol=1e-11)
        assert digest == checksum and iterations == it
        times.append(sec)
    assert len(times)==9
    runs[name] = dict(seconds=times, median_seconds=statistics.median(times),sha256=digest)
    print(name, runs[name]["median_seconds"],iterations,flush=True)

# Independent smooth likelihood optimizations on observed Adult covariates.
# For Cox use age-category indicators to define ordered strata of tied follow-up.
def compare(family, a, outcome, times=None):
    arg = family
    if times is not None:
        np.savetxt("target/times",times)
        arg += ":target/times"
    text = "".join(str(t)+" "+" ".join(f"{j+1}:{v}" for j,v in enumerate(row))+"\n" for t,row in zip(outcome,a))
    out = subprocess.check_output(["target/release/hdmlasso",arg,"ridge","0.12"],input=text,text=True)
    coef = np.fromstring(out.splitlines()[1],sep=",")[1:]
    if times is None:
        a = np.column_stack((np.ones(len(a)),a))
    else:
        coef = coef[1:]
        ends = np.searchsorted(-times,-times,side="right")-1
    def objective(b):
        t = a@b
        if family=="binomial":
            f = np.logaddexp(0,t)-outcome*t
            grad = special.expit(t)-outcome
        elif family=="poisson":
            f = np.exp(t)-outcome*t
            grad = np.exp(t)-outcome
        elif family=="cox":
            risk = np.exp(t).cumsum()[ends]
            f = outcome*(np.log(risk)-t)
            grad = np.exp(t)*np.bincount(ends,weights=outcome/risk,minlength=len(t))[::-1].cumsum()[::-1]-outcome
        else:
            grad = t-outcome
            f = grad**2/2
        reg = .12*b
        if times is None:
            reg[0]=0
        return f.mean()+.5*b@reg, a.T@grad/len(t)+reg
    result = optimize.minimize(objective,np.zeros_like(coef),jac=True,method="BFGS",tol=1e-10)
    np.testing.assert_allclose(coef,result.x,atol=5e-7,rtol=0)
    print(family,"SciPy parity passed")

a = X[:512,10:20].toarray()
event = (y[:512]+1)/2
for family in ["gaussian","binomial","poisson"]:
    compare(family,a,event)
times = X[:512,:6].toarray()@np.arange(1,7)
order = np.argsort(-times)
compare("cox",a[order],event[order],times[order])
# Reconstruct the post-selection treatment regression and HC0 sandwich in NumPy.
controls = X[:4096, [0,1,2,3,4,10,11,12,13,14,15,16,17]].toarray()
controls = controls[:,controls.std(axis=0)>0]
d = X[:4096, 67].toarray().ravel()
np.savetxt("target/treatment",d)
text = "".join(str(t)+" "+" ".join(f"{j+1}:{v}" for j,v in enumerate(row))+"\n" for t,row in zip(y,controls))
def infer(method, arg):
    return subprocess.check_output(["target/release/hdmlasso",method,arg,"-"],input=text,text=True).splitlines()[1:]
effect, se, selected = infer("pdslasso","target/treatment")[0].split(",")
ids = [int(t)-1 for t in selected.split()]
design = np.column_stack((d,np.ones(len(d)),controls[:,ids]))
inverse = np.linalg.pinv(design)
coef = inverse@y[:len(d)]
res = y[:len(d)]-design@coef
np.testing.assert_allclose([float(effect),float(se)],[coef[0],np.linalg.norm(inverse[0]*res)],atol=1e-10,rtol=0)
print("PDS refit and HC0 parity passed")
# Solve centered Lasso regressions independently by nonnegative variable splitting.
def dense_lasso(x, response, penalty):
    width = x.shape[1]
    def objective(v):
        r = x@(v[:width]-v[width:])-response
        g = x.T@r/len(r)
        return (r@r)/(2*len(r))+penalty*v.sum(), np.r_[g,-g]+penalty
    res = optimize.minimize(objective,np.zeros(2*width),jac=True,method="L-BFGS-B",
                            bounds=[(0,None)]*(2*width),options={"ftol":1e-15,"gtol":1e-11})
    assert res.success
    return res.x[:width]-res.x[width:]
out = np.array([np.fromstring(line,sep=",") for line in infer("debias","0.01,0.01,99")])
centered = controls-controls.mean(axis=0)
yc = y[:len(d)]-y[:len(d)].mean()
pilot = dense_lasso(centered,yc,.01)
scores = np.empty_like(centered)
for j,z in enumerate(centered.T):
    other = np.delete(centered,j,axis=1)
    v = z-other@dense_lasso(other,z,.01)
    scores[:,j] = v*(yc-centered@pilot)/np.mean(v*z)
np.testing.assert_allclose(out[:,1],pilot+scores.mean(axis=0),atol=1e-6,rtol=0)
np.testing.assert_allclose(out[:,2],scores.std(axis=0)/np.sqrt(len(d)),atol=1e-6,rtol=0)
print("Nodewise score parity passed")
result = dict(dataset="LIBSVM a9a",n=n,p=p,nnz=X.nnz,iterations=iterations,
              checksum="SHA256 of little-endian int64 round(beta * 1e9)",
              host=platform.platform(),cpu=output("sysctl","-n","machdep.cpu.brand_string") if platform.system()=="Darwin" else platform.machine(),
              rustc=output("rustc","-V"),clang=output("clang","--version").splitlines()[0],
              python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,
              warmups=1,runs=runs,speedup={k:runs[k]["median_seconds"]/runs["rust"]["median_seconds"] for k in ["clang","python"]})
Path("benchmarks/results.json").write_text(json.dumps(result,indent=2)+"\n")
