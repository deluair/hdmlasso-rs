use super::*;
use std::collections::BTreeMap;
/// Acklam inverse standard normal approximation.
fn quantile(p: f64) -> f64 {
    if p < 0.02425 {
        let t = (-2. * p.ln()).sqrt();
        return (((((-0.007784894002430293 * t - 0.3223964580411365) * t - 2.400758277161838)
            * t
            - 2.549732539343734)
            * t
            + 4.374664141464968)
            * t
            + 2.938163982698783)
            / ((((0.007784695709041462 * t + 0.3224671290700398) * t + 2.445134137142996) * t
                + 3.754408661907416)
                * t
                + 1.);
    }
    let q = p - 0.5;
    let r = q * q;
    (((((-39.69683028665376 * r + 220.9460984245205) * r - 275.9285104469687) * r
        + 138.357751867269)
        * r
        - 30.66479806614716)
        * r
        + 2.506628277459239)
        * q
        / (((((-54.47609879822406 * r + 161.5858368580409) * r - 155.6989798598866) * r
            + 66.80131188771972)
            * r
            - 13.28068155288572)
            * r
            + 1.)
}
struct Units {
    idx: Vec<usize>,
    count: usize,
}
impl Units {
    fn new(n: usize, ids: Option<&[usize]>) -> Result<Self> {
        if let Some(ids) = ids {
            if ids.len() != n {
                return Err("cluster dimension");
            }
            let mut map = BTreeMap::new();
            let idx = ids
                .iter()
                .map(|id| {
                    let next = map.len();
                    *map.entry(id).or_insert(next)
                })
                .collect();
            if map.len() < 2 {
                return Err("need independent clusters");
            }
            Ok(Self {
                idx,
                count: map.len(),
            })
        } else {
            Ok(Self {
                idx: (0..n).collect(),
                count: n,
            })
        }
    }
    fn sums(&self, a: &[f64], b: &[f64]) -> Vec<f64> {
        let mut v = vec![0.; self.count];
        for (i, &k) in self.idx.iter().enumerate() {
            v[k] += a[i] * b[i]
        }
        v
    }
}
fn center(v: &mut [f64]) -> f64 {
    let mean = v.iter().sum::<f64>() / v.len() as f64;
    for a in v {
        *a -= mean
    }
    mean
}
fn inner(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(u, v)| u * v).sum()
}
fn column(x: &Csc, j: usize) -> Vec<f64> {
    let mut c = vec![0.; x.n];
    x.add(j, 1., &mut c);
    c
}
// Twice-reorthogonalized modified Gram-Schmidt, with explicit rank failures.
fn ols(x: &Csc, y: &[f64], selected: &[usize]) -> Result<(Vec<f64>, f64, Vec<f64>)> {
    let k = selected.len();
    if k + 1 >= x.n {
        return Err("saturated refit");
    }
    let mut q: Vec<Vec<f64>> = Vec::new();
    let mut r = vec![0.; k * k];
    let mut means = vec![];
    let mut res = y.to_vec();
    let mut intercept = center(&mut res);
    let mut b = vec![0.; x.p()];
    for (i, &j) in selected.iter().enumerate() {
        let mut v = column(x, j);
        means.push(center(&mut v));
        let initial = sq(&v).sqrt();
        for _ in 0..2 {
            for (h, u) in q.iter().enumerate() {
                let z = inner(u, &v);
                r[h * k + i] += z;
                for (a, t) in v.iter_mut().zip(u) {
                    *a -= z * t
                }
            }
        }
        let norm = sq(&v).sqrt();
        if norm <= 1e-10 * initial || !norm.is_finite() {
            return Err("rank deficient refit");
        }
        r[i * k + i] = norm;
        for a in &mut v {
            *a /= norm
        }
        b[j] = inner(&v, &res);
        for (a, t) in res.iter_mut().zip(&v) {
            *a -= b[j] * t
        }
        q.push(v)
    }
    for (i, &j) in selected.iter().enumerate().rev() {
        for h in i + 1..k {
            b[j] -= r[i * k + h] * b[selected[h]]
        }
        b[j] /= r[i * k + i];
        intercept -= means[i] * b[j]
    }
    Ok((b, intercept, res))
}
#[derive(Clone, Copy, Debug)]
pub struct Rigorous {
    pub slack: f64,
    pub gamma: f64,
    pub tolerance: f64,
    pub max_iter: usize,
    pub post: bool,
}
impl Default for Rigorous {
    fn default() -> Self {
        Self {
            slack: 1.1,
            gamma: 0.1,
            tolerance: 1e-4,
            max_iter: 100,
            post: true,
        }
    }
}
#[derive(Debug)]
pub struct Selection {
    pub beta: Vec<f64>,
    pub intercept: f64,
    pub selected: Vec<usize>,
    pub loadings: Vec<f64>,
    pub lambda: f64,
    pub iterations: usize,
}
/// Iterated heteroskedastic or cluster score loadings with optional post-OLS.
pub fn rlasso(x: &Csc, y: &[f64], clusters: Option<&[usize]>, cfg: Rigorous) -> Result<Selection> {
    response(x, y)?;
    let u = Units::new(x.n, clusters)?;
    if !(cfg.slack > 1.
        && cfg.slack.is_finite()
        && cfg.gamma > 0.
        && cfg.gamma < 1.
        && cfg.tolerance > 0.
        && cfg.tolerance.is_finite())
    {
        return Err("invalid rigorous options");
    }
    let n = x.n as f64;
    let lambda = -cfg.slack * quantile(cfg.gamma / (2. * x.p() as f64)) / n.sqrt();
    let mut res = y.to_vec();
    center(&mut res);
    let mut loadings = vec![0.; x.p()];
    let mut sums = vec![0.; u.count];
    let means: Vec<_> = (0..x.p())
        .map(|j| x.col(j).1.iter().sum::<f64>() / n)
        .collect();
    let mut touched = Vec::with_capacity(u.count);
    let mut seen = vec![false; u.count];
    let mut base = vec![0.; u.count];
    for iter in 1..=cfg.max_iter {
        base.fill(0.);
        for (&e, &id) in res.iter().zip(&u.idx) {
            base[id] += e
        }
        let base_sq = sq(&base);
        let mut diff: f64 = 0.;
        for (j, a) in loadings.iter_mut().enumerate() {
            // Implicit centering: untouched clusters contribute mean_j^2 * base_g^2.
            let (rows, vals) = x.col(j);
            for (&i, &v) in rows.iter().zip(vals) {
                let id = u.idx[i];
                if !seen[id] {
                    seen[id] = true;
                    touched.push(id);
                    sums[id] = 0.;
                }
                sums[id] += v * res[i]
            }
            let mut used = 0.;
            let mut centered = 0.;
            for id in touched.drain(..) {
                seen[id] = false;
                used += base[id] * base[id];
                centered += (sums[id] - means[j] * base[id]).powi(2);
            }
            let next = ((centered + means[j].powi(2) * (base_sq - used).max(0.)) / n).sqrt();
            diff = diff.max((next - *a).abs() / next.max(*a).max(1e-14));
            *a = next;
        }
        let fit = path(
            x,
            y,
            Family::Gaussian,
            Penalty::Adaptive(&loadings),
            &[lambda],
            Options::default(),
        )?
        .remove(0);
        let selected: Vec<_> = fit
            .beta
            .iter()
            .enumerate()
            .filter_map(|(j, &a)| (a != 0.).then_some(j))
            .collect();
        let (beta, intercept, e) = if cfg.post {
            ols(x, y, &selected)?
        } else {
            let pred = x.predict(&fit.beta, fit.intercept)?;
            (
                fit.beta,
                fit.intercept,
                y.iter().zip(pred).map(|(a, b)| a - b).collect(),
            )
        };
        if diff <= cfg.tolerance {
            return Ok(Selection {
                beta,
                intercept,
                selected,
                loadings,
                lambda,
                iterations: iter,
            });
        }
        res = e;
    }
    Err("loadings did not stabilize")
}
#[derive(Debug)]
pub struct Effect {
    pub estimate: f64,
    pub se: f64,
    pub selected: Vec<usize>,
}
/// Post-double-selection with HC0 or CR0 score sandwich.
pub fn pdslasso(
    x: &Csc,
    y: &[f64],
    d: &[f64],
    clusters: Option<&[usize]>,
    cfg: Rigorous,
) -> Result<Effect> {
    let mut selected = rlasso(x, y, clusters, cfg)?.selected;
    selected.extend(rlasso(x, d, clusters, cfg)?.selected);
    selected.sort_unstable();
    selected.dedup();
    if selected.len() + 2 >= x.n {
        return Err("saturated treatment regression");
    }
    let mut e = ols(x, y, &selected)?.2;
    let v = ols(x, d, &selected)?.2;
    let denom = sq(&v);
    let mut dc = d.to_vec();
    center(&mut dc);
    if denom <= 1e-20 * sq(&dc) {
        return Err("unidentified treatment");
    }
    let estimate = inner(&v, &e) / denom;
    for (a, b) in e.iter_mut().zip(&v) {
        *a -= estimate * b
    }
    let se = sq(&Units::new(x.n, clusters)?.sums(&v, &e)).sqrt() / denom;
    if !se.is_finite() {
        return Err("invalid sandwich");
    }
    Ok(Effect {
        estimate,
        se,
        selected,
    })
}
#[derive(Debug, Clone, Copy)]
pub enum Precision {
    Nodewise(f64),
    /// Infinity-norm tolerance for JM minimum variance directions.
    Jm(f64),
}
#[derive(Debug, Clone, Copy)]
pub struct Inference {
    pub lambda: f64,
    pub precision: Precision,
    pub alpha: f64,
    pub draws: usize,
    pub seed: u64,
    pub threads: usize,
}
#[derive(Debug)]
pub struct Interval {
    pub target: usize,
    pub estimate: f64,
    pub se: f64,
    pub marginal: [f64; 2],
    pub simultaneous: Option<[f64; 2]>,
    pub precision: Vec<(usize, f64)>,
}
type Direction = (Vec<f64>, Vec<(usize, f64)>);
fn direction(x: &Csc, j: usize, method: Precision) -> Result<Direction> {
    let n = x.n as f64;
    let mut z = column(x, j);
    center(&mut z);
    if sq(&z) == 0. {
        return Err("constant target");
    }
    let mut b = match method {
        Precision::Nodewise(l) => {
            let fit = solve(
                x,
                &z,
                Family::Gaussian,
                Penalty::Lasso,
                &[l],
                Options::default(),
                Some(j),
            )?
            .remove(0);
            let mut a = fit.beta;
            for t in &mut a {
                *t = -*t
            }
            a[j] = 1.;
            let mut v = x.predict(&a, 0.)?;
            center(&mut v);
            let scale = inner(&v, &z) / n;
            if scale <= 0. {
                return Err("degenerate direction");
            }
            for t in &mut a {
                *t /= scale
            }
            a
        }
        Precision::Jm(mu) => {
            if !(mu > 0. && mu < 1.) {
                return Err("invalid JM tolerance");
            }
            // Dual: minimize b'Sb/2 - b_j + mu ||b||_1, S = Xc'Xc/n.
            let mut a = vec![0.; x.p()];
            let mut v = vec![0.; x.n];
            let mut offset = 0.;
            let means: Vec<_> = (0..x.p())
                .map(|k| x.col(k).1.iter().sum::<f64>() / n)
                .collect();
            let h: Vec<_> = (0..x.p())
                .map(|k| x.norm(k, &[]) / n - means[k].powi(2))
                .collect();
            let mut done = false;
            for _ in 0..20000 {
                for k in 0..x.p() {
                    if h[k] <= 0. {
                        continue;
                    }
                    let next = soft(
                        a[k] * h[k] + (k == j) as u8 as f64 - x.dot(k, &v) / n - means[k] * offset,
                        mu,
                    ) / h[k];
                    let diff = next - a[k];
                    if diff != 0. {
                        x.add(k, diff, &mut v);
                        offset -= diff * means[k];
                        a[k] = next
                    }
                }
                if (0..x.p()).all(|k| {
                    let g = x.dot(k, &v) / n + means[k] * offset - (k == j) as u8 as f64;
                    if a[k] == 0. {
                        g.abs() <= mu + 1e-8
                    } else {
                        (g + mu * a[k].signum()).abs() < 1e-8
                    }
                }) {
                    done = true;
                    break;
                }
            }
            if !done {
                return Err("JM infeasible or not converged");
            }
            a
        }
    };
    let mut v = x.predict(&b, 0.)?;
    center(&mut v);
    Ok((
        v,
        b.drain(..).enumerate().filter(|(_, a)| *a != 0.).collect(),
    ))
}
fn normal(state: &mut u64) -> f64 {
    let mut uniform = || {
        *state = state.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        (((z ^ (z >> 31)) >> 12) as f64 + 0.5) / 4503599627370496.
    };
    (-2. * uniform().ln()).sqrt() * (std::f64::consts::TAU * uniform()).cos()
}
/// Parallel target-wise one-step correction. Identical multipliers across targets.
pub fn debias(
    x: &Csc,
    y: &[f64],
    targets: &[usize],
    clusters: Option<&[usize]>,
    cfg: Inference,
) -> Result<Vec<Interval>> {
    if targets.is_empty()
        || targets.iter().any(|&j| j >= x.p())
        || cfg.threads == 0
        || !(cfg.alpha > 0. && cfg.alpha < 1.)
    {
        return Err("invalid inference options");
    }
    let u = Units::new(x.n, clusters)?;
    let fit = path(
        x,
        y,
        Family::Gaussian,
        Penalty::Lasso,
        &[cfg.lambda],
        Options::default(),
    )?
    .remove(0);
    let e: Vec<_> = x
        .predict(&fit.beta, fit.intercept)?
        .iter()
        .zip(y)
        .map(|(p, a)| a - p)
        .collect();
    let critical = -quantile(cfg.alpha / 2.);
    // Share common random numbers when they fit in 64 MiB. Larger jobs replay
    // the same stream per target to keep memory independent of n * draws.
    let mut seed = cfg.seed;
    let size = cfg.draws.saturating_mul(u.count);
    let cache: Vec<_> = if size <= 8_388_608 {
        (0..size).map(|_| normal(&mut seed)).collect()
    } else {
        Vec::new()
    };
    let worker = |chunk: &[usize]| -> Result<_> {
        let mut maxima = vec![0_f64; cfg.draws];
        let mut rows = Vec::new();
        for &j in chunk {
            let (v, precision) = direction(x, j, cfg.precision)?;
            let estimate = fit.beta[j] + inner(&v, &e) / x.n as f64;
            let mut scores = u.sums(&v, &e);
            center(&mut scores);
            let norm = sq(&scores).sqrt();
            let se = norm / x.n as f64;
            if !se.is_finite() || se <= 0. {
                return Err("degenerate scores");
            }
            let mut state = cfg.seed;
            for (i, a) in maxima.iter_mut().enumerate() {
                let draw = if cache.is_empty() {
                    scores.iter().map(|t| t * normal(&mut state)).sum::<f64>()
                } else {
                    inner(&scores, &cache[i * u.count..(i + 1) * u.count])
                } / norm;
                *a = a.max(draw.abs())
            }
            rows.push(Interval {
                target: j,
                estimate,
                se,
                marginal: [estimate - critical * se, estimate + critical * se],
                simultaneous: None,
                precision,
            })
        }
        Ok((rows, maxima))
    };
    let mut rows = vec![];
    let mut maxima = vec![0_f64; cfg.draws];
    std::thread::scope(|scope| -> Result<()> {
        let jobs: Vec<_> = targets
            .chunks(
                targets.len().div_ceil(
                    cfg.threads
                        .min(std::thread::available_parallelism().map_or(1, usize::from)),
                ),
            )
            .map(|c| scope.spawn(move || worker(c)))
            .collect();
        for job in jobs {
            let (r, m) = job.join().map_err(|_| "worker panic")??;
            rows.extend(r);
            for (a, b) in maxima.iter_mut().zip(m) {
                *a = a.max(b)
            }
        }
        Ok(())
    })?;
    if cfg.draws > 0 {
        maxima.sort_unstable_by(f64::total_cmp);
        let k = (((1. - cfg.alpha) * cfg.draws as f64).ceil() as usize).saturating_sub(1);
        let q = maxima[k];
        for r in &mut rows {
            r.simultaneous = Some([r.estimate - q * r.se, r.estimate + q * r.se])
        }
    }
    Ok(rows)
}
