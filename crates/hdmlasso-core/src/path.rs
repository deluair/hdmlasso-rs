use super::*;
#[derive(Clone, Copy, Debug)]
pub enum Family<'a> {
    Gaussian,
    Binomial,
    Poisson,
    /// Response is event indicator. Supply descending follow-up times.
    Cox(&'a [f64]),
}
#[derive(Clone, Copy, Debug)]
pub enum Penalty<'a> {
    Lasso,
    Ridge,
    ElasticNet(f64),
    Adaptive(&'a [f64]),
    /// Arbitrary group IDs, L1 fraction. Zero gives group Lasso.
    Group(&'a [usize], f64),
    Scad(f64),
    Mcp(f64),
}
#[derive(Clone, Copy, Debug)]
pub struct Options {
    pub intercept: bool,
    pub tolerance: f64,
    pub max_iter: usize,
    pub screening: bool,
}
impl Default for Options {
    fn default() -> Self {
        Self {
            intercept: true,
            tolerance: 1e-8,
            max_iter: 20000,
            screening: true,
        }
    }
}
#[derive(Clone, Debug)]
pub struct Fit {
    pub lambda: f64,
    pub intercept: f64,
    pub beta: Vec<f64>,
    pub iterations: usize,
    pub screened: usize,
    pub reentries: usize,
    pub objective: f64,
    /// Largest block KKT residual (including intercept score).
    pub stationarity: f64,
}
pub fn adaptive_weights(pilot: &[f64], power: f64, floor: f64) -> Result<Vec<f64>> {
    let v: Vec<_> = pilot
        .iter()
        .map(|a| a.abs().max(floor).powf(-power))
        .collect();
    if !(power > 0. && floor > 0.)
        || !power.is_finite()
        || !floor.is_finite()
        || pilot.iter().any(|a| !a.is_finite())
        || v.iter().any(|&a| a <= 0. || !a.is_finite())
    {
        return Err("invalid adaptive weights");
    }
    Ok(v)
}
impl Penalty<'_> {
    fn l1(self, j: usize) -> f64 {
        match self {
            Self::Ridge => 0.,
            Self::ElasticNet(a) | Self::Group(_, a) => a,
            Self::Adaptive(v) => v[j],
            _ => 1.,
        }
    }
    fn l2(self) -> f64 {
        match self {
            Self::Ridge => 1.,
            Self::ElasticNet(a) => 1. - a,
            _ => 0.,
        }
    }
    fn value(self, j: usize, t: f64, l: f64) -> f64 {
        match self {
            Self::Mcp(a) => {
                if t < a * l {
                    l * t - t * t / (2. * a)
                } else {
                    a * l * l / 2.
                }
            }
            Self::Scad(a) => {
                if t <= l {
                    l * t
                } else if t < a * l {
                    (2. * a * l * t - t * t - l * l) / (2. * (a - 1.))
                } else {
                    (a + 1.) * l * l / 2.
                }
            }
            _ => l * (self.l1(j) * t + self.l2() * t * t / 2.),
        }
    }
    // Global minimum of each piecewise quadratic, including concave segments.
    fn prox(self, j: usize, z: f64, h: f64, l: f64) -> f64 {
        let u = z.abs();
        let (a, lo, mid, curv) = match self {
            Self::Mcp(a) => (a, 0., u - l, h - 1. / a),
            Self::Scad(a) => (a, l, u - a * l / (a - 1.), h - 1. / (a - 1.)),
            _ => return soft(z, l * self.l1(j)) / (h + l * self.l2()),
        };
        let hi = a * l;
        let mut best = 0.;
        let mut val = 0.;
        for t in [
            ((u - l) / h).clamp(0., lo),
            lo,
            if curv > 0. {
                (mid / curv).clamp(lo, hi)
            } else {
                hi
            },
            hi,
            (u / h).max(hi),
        ] {
            let f = t * (h * t / 2. - u) + self.value(j, t, l);
            if f < val {
                best = t;
                val = f
            }
        }
        z.signum() * best
    }
}
fn loss(f: Family, y: &[f64], eta: &[f64], s: &mut [f64], w: &mut [f64]) -> f64 {
    let mut obj = 0.;
    if let Family::Cox(time) = f {
        // Prefix log-risk sums and reverse cumulative Breslow baseline in log space.
        let mut risk = f64::NEG_INFINITY;
        let mut i = 0;
        while i < y.len() {
            let start = i;
            while i < y.len() && time[i] == time[start] {
                risk = logadd(risk, eta[i]);
                i += 1
            }
            for k in start..i {
                w[k] = risk;
                obj += y[k] * (risk - eta[k])
            }
        }
        let mut base = f64::NEG_INFINITY;
        while i > 0 {
            let end = i;
            while i > 0 && time[i - 1] == time[end - 1] {
                i -= 1;
                if y[i] == 1. {
                    base = logadd(base, -w[i])
                }
            }
            for k in i..end {
                w[k] = (eta[k] + base).exp();
                s[k] = y[k] - w[k]
            }
        }
    } else {
        for (i, (&t, &a)) in eta.iter().zip(y).enumerate() {
            match f {
                Family::Gaussian => {
                    s[i] = a - t;
                    obj += s[i] * s[i] / 2.
                }
                Family::Binomial => {
                    let m = 1. / (1. + (-t).exp());
                    s[i] = a - m;
                    w[i] = m * (1. - m);
                    obj += t.max(0.) - a * t + (-t.abs()).exp().ln_1p()
                }
                Family::Poisson => {
                    w[i] = t.exp();
                    s[i] = a - w[i];
                    obj += w[i] - a * t
                }
                _ => unreachable!(),
            }
        }
    }
    obj / y.len() as f64
}
fn logadd(a: f64, b: f64) -> f64 {
    a.max(b) + (-(a - b).abs()).exp().ln_1p()
}
fn group_cost(p: Penalty, g: &[usize]) -> f64 {
    if let Penalty::Group(_, a) = p {
        (1. - a) * (g.len() as f64).sqrt()
    } else {
        0.
    }
}
fn eligible(p: Penalty, g: &[usize], score: &[f64], l: f64) -> bool {
    l <= 0.
        || g.iter()
            .map(|&j| soft(score[j], l * p.l1(j)).powi(2))
            .sum::<f64>()
            .sqrt()
            > l * group_cost(p, g)
}
pub fn path(
    x: &Csc,
    y: &[f64],
    family: Family,
    penalty: Penalty,
    lambdas: &[f64],
    opt: Options,
) -> Result<Vec<Fit>> {
    solve(x, y, family, penalty, lambdas, opt, None)
}
pub(crate) fn solve(
    x: &Csc,
    y: &[f64],
    family: Family,
    p: Penalty,
    ls: &[f64],
    opt: Options,
    skip: Option<usize>,
) -> Result<Vec<Fit>> {
    response(x, y)?;
    let m = x.p();
    let n = x.n as f64;
    if ls.is_empty()
        || ls.iter().any(|&a| a <= 0. || !a.is_finite())
        || ls.windows(2).any(|a| a[1] > a[0])
        || opt.tolerance <= 0.
        || !opt.tolerance.is_finite()
    {
        return Err("expected decreasing positive lambdas and positive tolerance");
    }
    let valid = match p {
        Penalty::Group(ids, a) => ids.len() == m && (0. ..=1.).contains(&a),
        Penalty::ElasticNet(a) => (0. ..=1.).contains(&a),
        Penalty::Adaptive(v) => v.len() == m && v.iter().all(|&a| a.is_finite() && a >= 0.),
        Penalty::Scad(a) => a.is_finite() && a > 2.,
        Penalty::Mcp(a) => a.is_finite() && a > 1.,
        _ => true,
    };
    if !valid {
        return Err("invalid penalty");
    }
    let intercept = opt.intercept && !matches!(family, Family::Cox(_));
    let mean = y.iter().sum::<f64>() / n;
    if matches!(family, Family::Binomial | Family::Cox(_)) && y.iter().any(|&a| a != 0. && a != 1.)
    {
        return Err("expected binary outcomes");
    }
    if let Family::Cox(t) = family {
        if t.len() != x.n
            || t.windows(2).any(|w| w[0] < w[1])
            || t.iter().any(|a| !a.is_finite())
            || mean == 0.
        {
            return Err("invalid Cox times/events");
        }
    }
    if matches!(family, Family::Poisson) && y.iter().any(|&a| a < 0.) {
        return Err("negative count");
    }
    let mut b0 = if intercept {
        match family {
            Family::Binomial => (mean / (1. - mean)).ln(),
            Family::Poisson => mean.ln(),
            _ => mean,
        }
    } else {
        0.
    };
    if !b0.is_finite() {
        return Err("no finite intercept");
    }
    let mut map = std::collections::BTreeMap::new();
    for j in 0..m {
        if Some(j) != skip {
            let id = if let Penalty::Group(ids, _) = p {
                ids[j]
            } else {
                j
            };
            map.entry(id).or_insert_with(Vec::new).push(j)
        }
    }
    let groups: Vec<_> = map.into_values().collect();
    let gaussian = matches!(family, Family::Gaussian);
    let mut beta = vec![0.; m];
    let mut eta = vec![b0; if gaussian { 0 } else { x.n }];
    let mut s = vec![0.; x.n];
    let mut w = vec![0.; if gaussian { 0 } else { x.n }];
    let mut obj = if gaussian {
        for (a, &t) in s.iter_mut().zip(y) {
            *a = t - b0;
        }
        0. // Exact Gaussian loss is only needed at convergence.
    } else {
        loss(family, y, &eta, &mut s, &mut w)
    };
    let mut grad = vec![0.; m];
    if opt.screening {
        for (j, a) in grad.iter_mut().enumerate() {
            *a = x.dot(j, &s) / n;
        }
    }
    let mut h: Vec<_> = (0..m).map(|j| x.norm(j, &w) / n).collect();
    if !obj.is_finite() || grad.iter().chain(&h).any(|a| !a.is_finite()) {
        return Err("nonfinite initial score or curvature");
    }
    let mut trial = beta.clone();
    let mut tmp = eta.clone();
    let mut out = Vec::with_capacity(ls.len());
    let mut last = ls[0];
    for &l in ls {
        let slope = match p {
            Penalty::Scad(a) => (a - 1.) / (a - 2.),
            Penalty::Mcp(a) => a / (a - 1.),
            _ => 1.,
        };
        let cutoff = l - slope * (last - l);
        let mut active: Vec<_> = groups
            .iter()
            .map(|g| {
                !opt.screening
                    || p.l2() == 1.
                    || g.iter().any(|&j| beta[j] != 0.)
                    || eligible(p, g, &grad, cutoff)
            })
            .collect();
        let screened = active.iter().filter(|&&a| !a).count();
        let mut reentries = 0;
        let mut working: Vec<_> = active
            .iter()
            .enumerate()
            .filter_map(|(i, &on)| on.then_some(i))
            .collect();
        let cost = |b: &[f64]| {
            groups
                .iter()
                .map(|g| {
                    g.iter().map(|&j| p.value(j, b[j].abs(), l)).sum::<f64>()
                        + l * group_cost(p, g) * g.iter().map(|&j| b[j] * b[j]).sum::<f64>().sqrt()
                })
                .sum::<f64>()
        };
        let mut total = obj + cost(&beta);
        let mut iter = 0;
        let mut stationarity;
        loop {
            iter += 1;
            if iter > opt.max_iter {
                return Err("path failed to converge");
            }
            if !gaussian {
                trial.copy_from_slice(&beta);
            }
            let d0 = if intercept {
                s.iter().sum::<f64>()
                    / if gaussian {
                        n
                    } else {
                        w.iter().sum::<f64>().max(1e-15)
                    }
            } else {
                0.
            };
            if d0 != 0. {
                for (i, a) in s.iter_mut().enumerate() {
                    *a -= if gaussian { d0 } else { w[i] * d0 }
                }
            }
            let mut delta = d0.abs();
            for &id in &working {
                let g = &groups[id];
                let mut bound = 0.;
                for &j in g {
                    if !gaussian {
                        h[j] = x.norm(j, &w) / n
                    }
                    bound += h[j]
                }
                let bound = bound.max(1e-14);
                let mut norm = 0.;
                for &j in g {
                    let z = beta[j] * bound + x.dot(j, &s) / n;
                    if !z.is_finite() {
                        return Err("nonfinite coordinate score");
                    }
                    trial[j] = p.prox(j, z, bound, l);
                    norm += trial[j] * trial[j]
                }
                let factor = if norm > 0. {
                    (1. - l * group_cost(p, g) / (bound * norm.sqrt())).max(0.)
                } else {
                    1.
                };
                for &j in g {
                    trial[j] *= factor;
                    let d = trial[j] - beta[j];
                    delta = delta.max(d.abs());
                    if d != 0. {
                        if gaussian {
                            beta[j] = trial[j];
                            x.add(j, -d, &mut s)
                        } else {
                            let (r, v) = x.col(j);
                            for (&i, &a) in r.iter().zip(v) {
                                s[i] -= d * w[i] * a
                            }
                        }
                    }
                }
            }
            if gaussian {
                b0 += d0;
            } else {
                let mut step = 1.;
                loop {
                    for (t, &a) in tmp.iter_mut().zip(&eta) {
                        *t = a + step * d0
                    }
                    for (j, (&a, &b)) in trial.iter().zip(&beta).enumerate() {
                        if a != b {
                            x.add(j, a - b, &mut tmp)
                        }
                    }
                    obj = loss(family, y, &tmp, &mut s, &mut w);
                    let next = obj + cost(&trial);
                    if next.is_finite() && next <= total + 1e-13 * (1. + total.abs()) {
                        total = next;
                        break;
                    }
                    step *= 0.5;
                    if step < 1e-14 {
                        return Err("line search failed");
                    }
                    for (a, &b) in trial.iter_mut().zip(&beta) {
                        *a = (*a + b) / 2.
                    }
                }
                b0 += step * d0;
                std::mem::swap(&mut beta, &mut trial);
                std::mem::swap(&mut eta, &mut tmp);
            }
            if delta <= opt.tolerance {
                if gaussian {
                    obj = sq(&s) / (2. * n);
                    total = obj + cost(&beta);
                    if !total.is_finite() {
                        return Err("nonfinite solution");
                    }
                }
                for (j, a) in grad.iter_mut().enumerate() {
                    *a = x.dot(j, &s) / n
                }
                if grad.iter().any(|a| !a.is_finite()) {
                    return Err("nonfinite gradient");
                }
                stationarity = if intercept {
                    s.iter().sum::<f64>().abs() / n
                } else {
                    0.
                };
                let mut ok = true;
                for (id, (g, on)) in groups.iter().zip(&mut active).enumerate() {
                    if *on {
                        // Recheck all coordinates at the same final iterate. Use the
                        // penalty derivative for nonconvex stationarity, not a global prox.
                        let group_norm = g.iter().map(|&j| beta[j].powi(2)).sum::<f64>().sqrt();
                        let mut excess = 0.;
                        for &j in g {
                            let t = beta[j].abs();
                            let slope = match p {
                                Penalty::Scad(a) if t > l => ((a * l - t) / (a - 1.)).max(0.),
                                Penalty::Mcp(a) => (l - t / a).max(0.),
                                _ => l * (p.l1(j) + p.l2() * t),
                            };
                            let error = if t == 0. {
                                (grad[j].abs() - slope).max(0.)
                            } else {
                                (grad[j]
                                    - beta[j].signum() * slope
                                    - l * group_cost(p, g) * (beta[j] / group_norm))
                                    .abs()
                            };
                            excess += error * error;
                        }
                        let threshold = if group_norm == 0. {
                            l * group_cost(p, g)
                        } else {
                            0.
                        };
                        stationarity = stationarity.max(excess.sqrt() - threshold);
                    } else if eligible(p, g, &grad, l) {
                        *on = true;
                        working.push(id);
                        reentries += 1;
                        ok = false
                    }
                }
                if ok {
                    break;
                }
            }
        }
        out.push(Fit {
            lambda: l,
            intercept: b0,
            beta: beta.clone(),
            iterations: iter,
            screened,
            reentries,
            objective: total,
            stationarity,
        });
        last = l;
    }
    Ok(out)
}
