use super::*;
use nalgebra::{DMatrix, DVector};
use std::collections::BTreeMap;
/// Acklam inverse standard normal approximation.
fn quantile(p: f64) -> f64 {
    let z = approx_quantile(p);
    let err = 0.5 * libm::erfc(-z / std::f64::consts::SQRT_2) - p;
    z - err * (std::f64::consts::TAU).sqrt() * (z * z / 2.).exp()
}
fn approx_quantile(p: f64) -> f64 {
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
// Neumaier summation for projections and sandwich cross-products.
fn compensated(terms: impl Iterator<Item = f64>) -> f64 {
    let (mut sum, mut correction) = (0_f64, 0_f64);
    for a in terms {
        let next = sum + a;
        correction += if sum.abs() >= a.abs() {
            (sum - next) + a
        } else {
            (a - next) + sum
        };
        sum = next;
    }
    sum + correction
}
fn center(v: &mut [f64]) -> f64 {
    let origin = v[0];
    let mean = origin + compensated(v.iter().map(|a| a - origin)) / v.len() as f64;
    for a in v {
        *a -= mean
    }
    mean
}
fn inner(a: &[f64], b: &[f64]) -> f64 {
    compensated(a.iter().zip(b).map(|(u, v)| u * v))
}
fn column(x: &Csc, j: usize) -> Vec<f64> {
    let mut c = vec![0.; x.n];
    x.add(j, 1., &mut c);
    c
}

// Householder QR of equilibrated centered controls. Only the leading
// independent pivots participate in triangular solves and leverages.
struct Projection {
    q: DMatrix<f64>,
    r: DMatrix<f64>,
    order: DVector<usize>,
    means: Vec<f64>,
    scales: Vec<f64>,
}
impl Projection {
    fn new(x: &Csc, selected: &[usize]) -> Result<Self> {
        let k = selected.len();
        let mut a = DMatrix::zeros(x.n, k);
        let mut means = vec![0.; k];
        let mut scales = vec![0.; k];
        for (i, &j) in selected.iter().enumerate() {
            let mut col = a.column_mut(i);
            x.add(j, 1., col.as_mut_slice());
            means[i] = center(col.as_mut_slice());
            scales[i] = col.norm();
            if !scales[i].is_finite() {
                return Err("nonfinite refit");
            }
            if scales[i] > 0. {
                col /= scales[i];
            }
        }
        let qr = a.col_piv_qr();
        let r = qr.r();
        let mut order = DVector::from_iterator(k, 0..k);
        qr.p().permute_rows(&mut order);
        let rank = (0..k.min(x.n)).take_while(|&i| r[(i, i)] > 1e-10).count();
        if rank + 1 >= x.n {
            return Err("saturated refit");
        }
        Ok(Self {
            q: qr.q().columns(0, rank).into_owned(),
            r,
            order,
            means,
            scales,
        })
    }
    fn residual(&self, y: &[f64]) -> Vec<f64> {
        let mut e = y.to_vec();
        center(&mut e);
        for u in self.q.column_iter() {
            let z = inner(u.as_slice(), &e);
            for (a, b) in e.iter_mut().zip(u.iter()) {
                *a -= z * b;
            }
        }
        e
    }
}
fn ols(x: &Csc, y: &[f64], selected: &[usize]) -> Result<(Vec<f64>, f64, Vec<f64>)> {
    let qr = Projection::new(x, selected)?;
    let mut e = y.to_vec();
    let mut intercept = center(&mut e);
    let rank = qr.q.ncols();
    let mut b = vec![0.; x.p()];
    let mut z = qr.q.tr_mul(&DVector::from_column_slice(&e));
    for i in (0..rank).rev() {
        for j in i + 1..rank {
            z[i] -= qr.r[(i, j)] * z[j];
        }
        z[i] /= qr.r[(i, i)];
        let idx = qr.order[i];
        b[selected[idx]] = z[i] / qr.scales[idx];
        intercept -= qr.means[idx] * b[selected[idx]];
    }
    if !intercept.is_finite() || b.iter().any(|v| !v.is_finite()) {
        return Err("nonfinite refit");
    }
    Ok((b, intercept, qr.residual(y)))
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
    if !lambda.is_finite() {
        return Err("invalid rigorous penalty");
    }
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
            if !next.is_finite() {
                return Err("nonfinite rigorous loading");
            }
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
#[derive(Debug, Clone, Copy)]
pub enum Variance {
    Hc0,
    Hc1,
    Hc2,
    Hc3,
    Cr0,
    Crv1,
    Crv2,
    Crv3,
    /// Bartlett kernel in observation order.
    Hac(usize),
    /// Standard deviation of Gaussian multiplier perturbations of unit scores.
    Bootstrap {
        draws: usize,
        seed: u64,
    },
}
#[derive(Debug)]
pub struct Effect {
    pub estimate: f64,
    pub se: f64,
    pub selected: Vec<usize>,
    /// Full treatment regression rank, including intercept.
    pub rank: usize,
    pub max_leverage: f64,
    pub treatment_ss: f64,
}
pub fn pdslasso(
    x: &Csc,
    y: &[f64],
    d: &[f64],
    clusters: Option<&[usize]>,
    cfg: Rigorous,
) -> Result<Effect> {
    pdslasso_with(
        x,
        y,
        d,
        clusters,
        cfg,
        if clusters.is_some() {
            Variance::Cr0
        } else {
            Variance::Hc0
        },
    )
}

// Apply (I - Q_g Q_g')^-a through the small Q_g' Q_g eigensystem.
// The correction f(t)=((1-t)^(-a)-1)/t is evaluated without cancellation.
fn adjusted_meat(u: &Units, q: &DMatrix<f64>, v: &[f64], e: &[f64], cr3: bool) -> Result<f64> {
    let mut groups = vec![vec![]; u.count];
    for (i, &g) in u.idx.iter().enumerate() {
        groups[g].push(i);
    }
    let mut meat = 0.;
    for ids in groups {
        let block = q.select_rows(&ids);
        let eig = block
            .tr_mul(&block)
            .try_symmetric_eigen(1e-14, 10000)
            .ok_or("cluster decomposition failed")?;
        let mut score = ids.iter().map(|&i| v[i] * e[i]).sum::<f64>();
        let project = |z: &[f64]| {
            eig.eigenvectors
                .tr_mul(&block.tr_mul(&DVector::from_iterator(
                    ids.len(),
                    ids.iter().map(|&i| z[i]),
                )))
        };
        let a = project(v);
        let b = project(e);
        for (j, &t) in eig.eigenvalues.iter().enumerate() {
            let h = 1. - t;
            if h <= 1e-10 {
                return Err("singular cluster leverage");
            }
            score += a[j] * b[j] / if cr3 { h } else { h.sqrt() * (1. + h.sqrt()) };
        }
        meat += score * score;
    }
    Ok(if cr3 {
        meat * (u.count - 1) as f64 / u.count as f64
    } else {
        meat
    })
}
pub fn pdslasso_with(
    x: &Csc,
    y: &[f64],
    d: &[f64],
    clusters: Option<&[usize]>,
    cfg: Rigorous,
    variance: Variance,
) -> Result<Effect> {
    let mut selected = rlasso(x, y, clusters, cfg)?.selected;
    selected.extend(rlasso(x, d, clusters, cfg)?.selected);
    selected.sort_unstable();
    selected.dedup();
    treatment_refit(x, y, d, &selected, clusters, variance)
}
/// Frisch-Waugh-Lovell regression for a given support, with fixed-support uncertainty.
pub fn treatment_refit(
    x: &Csc,
    y: &[f64],
    d: &[f64],
    selected: &[usize],
    clusters: Option<&[usize]>,
    variance: Variance,
) -> Result<Effect> {
    use Variance::*;
    response(x, y)?;
    response(x, d)?;
    if selected.iter().any(|&j| j >= x.p()) {
        return Err("unknown control");
    }
    if !matches!(variance, Bootstrap { .. })
        && clusters.is_some() != matches!(variance, Cr0 | Crv1 | Crv2 | Crv3)
    {
        return Err("variance and cluster specification disagree");
    }
    let u = Units::new(x.n, clusters)?;
    let qr = Projection::new(x, selected)?;
    let rank = qr.q.ncols() + 2;
    if rank >= x.n {
        return Err("saturated treatment regression");
    }
    let mut e = qr.residual(y);
    let v = qr.residual(d);
    let denom = inner(&v, &v);
    let mut dc = d.to_vec();
    center(&mut dc);
    if !denom.is_finite() || denom <= 1e-20 * sq(&dc) {
        return Err("unidentified treatment");
    }
    let estimate = inner(&v, &e) / denom;
    let n = x.n as f64;
    let mut max_leverage = 0_f64;
    for (i, (a, b)) in e.iter_mut().zip(&v).enumerate() {
        *a -= estimate * b;
        let h = 1. / n + qr.q.row(i).norm_squared() + b * b / denom;
        max_leverage = max_leverage.max(h);
        if matches!(variance, Hc2 | Hc3) {
            if 1. - h <= 1e-10 {
                return Err("unit leverage");
            }
            *a /= if matches!(variance, Hc2) {
                (1. - h).sqrt()
            } else {
                1. - h
            };
        }
    }
    let s = u.sums(&v, &e);
    let g = u.count as f64;
    let df = (x.n - rank) as f64;
    let meat = match variance {
        Hc0 | Hc2 | Hc3 | Cr0 => sq(&s),
        Hc1 => sq(&s) * n / df,
        Crv1 => sq(&s) * g / (g - 1.) * (n - 1.) / df,
        Crv2 | Crv3 => {
            let mut q = qr.q.insert_columns(rank - 2, 2, 1. / n.sqrt());
            for i in 0..x.n {
                q[(i, rank - 1)] = v[i] / denom.sqrt();
            }
            adjusted_meat(&u, &q, &v, &e, matches!(variance, Crv3))?
        }
        Hac(lags) => {
            if lags >= x.n {
                return Err("HAC lag exceeds sample");
            }
            let mut total = sq(&s);
            for h in 1..=lags {
                total += 2. * (1. - h as f64 / (lags + 1) as f64) * inner(&s[h..], &s[..x.n - h]);
            }
            total
        }
        Bootstrap { draws, mut seed } => {
            if draws < 2 {
                return Err("need two or more bootstrap draws");
            }
            let (mut mean, mut ss) = (0., 0.);
            for i in 1..=draws {
                let draw = s.iter().map(|a| a * normal(&mut seed)).sum::<f64>();
                let diff = draw - mean;
                mean += diff / i as f64;
                ss += diff * (draw - mean);
            }
            ss / (draws - 1) as f64
        }
    };
    let se = meat.sqrt() / denom;
    if !estimate.is_finite() || !se.is_finite() {
        return Err("invalid sandwich");
    }
    Ok(Effect {
        estimate,
        se,
        selected: selected.to_vec(),
        rank,
        max_leverage,
        treatment_ss: denom,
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
    if sq(&z) == 0. || !sq(&z).is_finite() {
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
                Options {
                    tolerance: 1e-12,
                    ..Options::default()
                },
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
                        g.abs() <= mu + 1e-11
                    } else {
                        (g + mu * a[k].signum()).abs() < 1e-11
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
    if cfg.draws > isize::MAX as usize / std::mem::size_of::<f64>() {
        return Err("invalid bootstrap dimensions");
    }
    let fit = path(
        x,
        y,
        Family::Gaussian,
        Penalty::Lasso,
        &[cfg.lambda],
        Options {
            tolerance: 1e-12,
            ..Options::default()
        },
    )?
    .remove(0);
    let e: Vec<_> = x
        .predict(&fit.beta, fit.intercept)?
        .iter()
        .zip(y)
        .map(|(p, a)| a - p)
        .collect();
    let critical = -quantile(cfg.alpha / 2.);
    if !critical.is_finite() {
        return Err("invalid critical value");
    }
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
            if !estimate.is_finite() || !se.is_finite() || se <= 0. {
                return Err("degenerate scores");
            }
            let mut state = cfg.seed;
            for (i, a) in maxima.iter_mut().enumerate() {
                let draw = if cache.is_empty() {
                    scores.iter().map(|t| t * normal(&mut state)).sum::<f64>()
                } else {
                    dense_dot(&scores, &cache[i * u.count..(i + 1) * u.count])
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

/// Orthogonal partialling-out score, with out-of-fold nuisance predictions.
#[derive(Debug)]
pub struct PartialEffect {
    pub estimate: f64,
    pub se: f64,
    pub outcome_residuals: Vec<f64>,
    pub treatment_residuals: Vec<f64>,
}

/// Use externally assigned folds. An independent unit cannot span test folds.
/// Standard errors use unadjusted observation or cluster scores.
pub fn crossfit(
    x: &Csc,
    y: &[f64],
    d: &[f64],
    folds: &[usize],
    clusters: Option<&[usize]>,
    cfg: Rigorous,
) -> Result<PartialEffect> {
    response(x, y)?;
    response(x, d)?;
    if folds.len() != x.n {
        return Err("fold dimension");
    }
    let units = Units::new(x.n, clusters)?;
    let mut assignments = vec![None; units.count];
    let mut tests = BTreeMap::new();
    for (i, (&fold, &g)) in folds.iter().zip(&units.idx).enumerate() {
        if assignments[g].replace(fold).is_some_and(|f| f != fold) {
            return Err("cluster split across folds");
        }
        tests.entry(fold).or_insert_with(Vec::new).push(i);
    }
    if tests.len() < 2 {
        return Err("need at least two folds");
    }
    let mut u = vec![0.; x.n];
    let mut v = vec![0.; x.n];
    for (fold, test) in tests {
        let train: Vec<_> = (0..x.n).filter(|&i| folds[i] != fold).collect();
        let mut index = vec![None; x.n];
        for (k, &i) in train.iter().enumerate() {
            index[i] = Some(k);
        }
        let (mut ptr, mut row, mut values) = (vec![0], vec![], vec![]);
        for j in 0..x.p() {
            let (r, a) = x.col(j);
            for (&i, &val) in r.iter().zip(a) {
                if let Some(k) = index[i] {
                    row.push(k);
                    values.push(val);
                }
            }
            ptr.push(row.len());
        }
        let features = Csc::new(train.len(), ptr, row, values)?;
        let groups = clusters.map(|ids| train.iter().map(|&i| ids[i]).collect::<Vec<_>>());
        for (target, out) in [(y, &mut u), (d, &mut v)] {
            let labels: Vec<_> = train.iter().map(|&i| target[i]).collect();
            let fit = rlasso(&features, &labels, groups.as_deref(), cfg)?;
            let pred = x.predict(&fit.beta, fit.intercept)?;
            for &i in &test {
                out[i] = target[i] - pred[i];
            }
        }
    }
    let denom = inner(&v, &v);
    let mut dc = d.to_vec();
    center(&mut dc);
    let variation = sq(&dc);
    if variation == 0. || denom <= 1e-20 * variation {
        return Err("unidentified treatment");
    }
    let estimate = inner(&u, &v) / denom;
    let e: Vec<_> = u.iter().zip(&v).map(|(a, b)| a - estimate * b).collect();
    let se = sq(&units.sums(&v, &e)).sqrt() / denom;
    if !estimate.is_finite() || !se.is_finite() {
        return Err("invalid partialling-out score");
    }
    Ok(PartialEffect {
        estimate,
        se,
        outcome_residuals: u,
        treatment_residuals: v,
    })
}
