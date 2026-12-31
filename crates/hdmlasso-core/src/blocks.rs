//! Parallel no-intercept Gaussian elastic net for designs with disjoint row spans.
use super::*;
use std::ops::Range;

struct Block {
    rows: Range<usize>,
    cols: Vec<usize>,
}

fn partition(x: &Csc) -> Vec<Block> {
    let mut spans: Vec<_> = (0..x.p())
        .filter_map(|j| {
            let rows = x.col(j).0;
            Some((*rows.first()?, *rows.last()? + 1, j))
        })
        .collect();
    spans.sort_unstable();
    let mut blocks: Vec<Block> = vec![];
    for (start, end, j) in spans {
        if let Some(b) = blocks.last_mut().filter(|b| start < b.rows.end) {
            b.rows.end = b.rows.end.max(end);
            b.cols.push(j);
        } else {
            blocks.push(Block {
                rows: start..end,
                cols: vec![j],
            });
        }
    }
    for b in &mut blocks {
        b.cols.sort_unstable();
    }
    blocks
}

/// Solve a single Gaussian elastic net without an intercept or screening.
/// Independent blocks use the full sample normalization and stop separately.
/// Overlapping column spans are merged conservatively, preserving cyclic order.
pub fn block_elastic_net(
    x: &Csc,
    y: &[f64],
    alpha: f64,
    lambda: f64,
    tolerance: f64,
    max_iter: usize,
    threads: usize,
) -> Result<Fit> {
    response(x, y)?;
    if !(0. ..=1.).contains(&alpha)
        || !(lambda > 0. && tolerance > 0.)
        || !lambda.is_finite()
        || !tolerance.is_finite()
        || threads == 0
        || max_iter == 0
    {
        return Err("invalid block options");
    }
    let blocks = partition(x);
    let threads = threads
        .min(std::thread::available_parallelism().map_or(1, usize::from))
        .min(blocks.len());
    let n = x.n as f64;
    let l1 = lambda * alpha;
    let l2 = lambda * (1. - alpha);
    let solve_block = |b: &Block| -> Result<_> {
        let mut residual = y[b.rows.clone()].to_vec();
        let mut beta = vec![0.; b.cols.len()];
        let h: Vec<_> = b
            .cols
            .iter()
            .map(|&j| (x.norm(j, &[]) / n).max(1e-14))
            .collect();
        for sweep in 1..=max_iter {
            let mut delta = 0_f64;
            for ((&j, a), &curvature) in b.cols.iter().zip(&mut beta).zip(&h) {
                let (rows, values) = x.col(j);
                let offset = b.rows.start;
                let contiguous = span(rows).map(|start| start - offset);
                let dot = if let Some(k) = contiguous {
                    dense_dot(values, &residual[k..k + rows.len()])
                } else {
                    rows.iter()
                        .zip(values)
                        .map(|(&i, &v)| v * residual[i - offset])
                        .sum()
                };
                let z = *a * curvature + dot / n;
                if !z.is_finite() || !curvature.is_finite() {
                    return Err("invalid block score");
                }
                let next = soft(z, l1) / (curvature + l2);
                let diff = next - *a;
                if diff != 0. {
                    if let Some(k) = contiguous {
                        for (r, &v) in residual[k..k + rows.len()].iter_mut().zip(values) {
                            *r -= diff * v;
                        }
                    } else {
                        for (&i, &v) in rows.iter().zip(values) {
                            residual[i - offset] -= diff * v;
                        }
                    }
                    *a = next;
                    delta = delta.max(diff.abs());
                }
            }
            if delta <= tolerance {
                return Ok((sweep, beta));
            }
        }
        Err("block failed to converge")
    };
    let mut beta = vec![0.; x.p()];
    let mut iterations = 0;
    std::thread::scope(|scope| -> Result<()> {
        let jobs: Vec<_> = (0..threads)
            .map(|worker| {
                let slice = blocks.iter().skip(worker).step_by(threads);
                let solve = &solve_block;
                scope.spawn(move || {
                    slice
                        .map(|b| Ok((b, solve(b)?)))
                        .collect::<Result<Vec<_>>>()
                })
            })
            .collect();
        for job in jobs {
            for (b, (it, coef)) in job.join().map_err(|_| "block worker panic")?? {
                iterations = iterations.max(it);
                for (&j, a) in b.cols.iter().zip(coef) {
                    beta[j] = a;
                }
            }
        }
        Ok(())
    })?;
    let mut residual = x.predict(&beta, 0.)?;
    for (r, t) in residual.iter_mut().zip(y) {
        *r = t - *r;
    }
    let objective =
        (sq(&residual) / n + l2 * sq(&beta)) / 2. + l1 * beta.iter().map(|a| a.abs()).sum::<f64>();
    let mut stationarity = 0_f64;
    for (j, &a) in beta.iter().enumerate() {
        let g = x.dot(j, &residual) / n - l2 * a;
        if !g.is_finite() || !objective.is_finite() {
            return Err("nonfinite block solution");
        }
        stationarity = stationarity.max(if a == 0. {
            g.abs() - l1
        } else {
            (g - l1 * a.signum()).abs()
        });
    }
    Ok(Fit {
        lambda,
        beta,
        intercept: 0.,
        iterations,
        screened: 0,
        reentries: 0,
        objective,
        stationarity,
    })
}
