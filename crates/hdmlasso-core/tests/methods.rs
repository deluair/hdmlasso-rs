use hdmlasso_core::*;
fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 2e-6, "{a} vs {b}")
}
fn walsh(k: usize, n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| {
            if (i & k).count_ones() % 2 == 0 {
                1.
            } else {
                -1.
            }
        })
        .collect()
}
fn design(p: usize, n: usize) -> Csc {
    Csc::columns(&(1..=p).map(|k| walsh(k, n)).collect::<Vec<_>>()).unwrap()
}
fn fit(x: &Csc, y: &[f64], pen: Penalty, l: f64) -> Fit {
    path(x, y, Family::Gaussian, pen, &[l], Options::default())
        .unwrap()
        .remove(0)
}
#[test]
fn orthogonal_thresholds() {
    let x = design(3, 16);
    let y = x.predict(&[0.4, 2., 5.], 7.).unwrap();
    for (p, expected) in [
        (Penalty::Lasso, [0., 1., 4.]),
        (Penalty::Ridge, [0.2, 1., 2.5]),
        (Penalty::ElasticNet(0.5), [0., 1., 3.]),
        (Penalty::Adaptive(&[0.2, 1., 7.]), [0.2, 1., 0.]),
        (Penalty::Scad(3.7), [0., 1., 5.]),
        (Penalty::Mcp(3.), [0., 1.5, 5.]),
    ] {
        let f = fit(&x, &y, p, 1.);
        close(f.intercept, 7.);
        for (a, b) in f.beta.into_iter().zip(expected) {
            close(a, b)
        }
    }
    close(
        fit(&x, &y, Penalty::Scad(3.7), 0.75).beta[1],
        (2. * 2.7 - 3.7 * 0.75) / 1.7,
    );
    assert_eq!(
        adaptive_weights(&[0., -2.], 1., 0.25).unwrap(),
        vec![4., 0.5]
    );
}
#[test]
fn block_thresholds() {
    let x = design(3, 16);
    let y = x.predict(&[3., 0.2, 4.], 0.).unwrap();
    for a in [0., 0.3, 1.] {
        let f = fit(&x, &y, Penalty::Group(&[7, 8, 7], a), 1.);
        let factor = 1. - (1. - a) * 2_f64.sqrt() / ((3. - a).powi(2) + (4. - a).powi(2)).sqrt();
        close(f.beta[0], (3. - a) * factor);
        close(f.beta[2], (4. - a) * factor);
        close(f.beta[1], 0.)
    }
}
#[test]
fn screened_paths_match_full_sweeps() {
    let x = design(10, 64);
    let y = x
        .predict(&[1., 0.5, 0., 0.3, 0., 0., 0., 0., 0., 0.], 0.)
        .unwrap();
    let labels: Vec<_> = y.iter().map(|&a| if a > 0. { 1. } else { 0. }).collect();
    let times: Vec<_> = (0..64).rev().map(|i| (i / 2) as f64).collect();
    for family in [
        Family::Gaussian,
        Family::Binomial,
        Family::Poisson,
        Family::Cox(&times),
    ] {
        for p in [
            Penalty::Lasso,
            Penalty::Ridge,
            Penalty::ElasticNet(0.6),
            Penalty::Group(&[0, 0, 1, 1, 2, 2, 3, 3, 4, 4], 0.3),
            Penalty::Adaptive(&[1.; 10]),
        ] {
            let ls = [0.4, 0.35, 0.3, 0.2, 0.1];
            let a = path(&x, &labels, family, p, &ls, Options::default()).unwrap();
            let b = path(
                &x,
                &labels,
                family,
                p,
                &ls,
                Options {
                    screening: false,
                    ..Default::default()
                },
            )
            .unwrap();
            for (u, v) in a.iter().zip(b) {
                close(u.objective, v.objective);
                for (&s, t) in u.beta.iter().zip(v.beta) {
                    close(s, t)
                }
            }
        }
    }
}
#[test]
fn rigorous_and_double_selection() {
    let n = 256;
    let x = design(5, n);
    let mut d = x.predict(&[2., 0., 0., 0., 0.], 0.).unwrap();
    let mut y = x.predict(&[0., 3., 0., 0., 0.], 1.).unwrap();
    for (i, (v, e)) in walsh(6, n).into_iter().zip(walsh(7, n)).enumerate() {
        d[i] += v;
        y[i] += 1.5 * d[i] + e
    }
    let clusters: Vec<_> = (0..n).map(|i| i % 128).collect();
    for c in [None, Some(clusters.as_slice())] {
        let cfg = Rigorous::default();
        let r = rlasso(&x, &d, c, cfg).unwrap();
        assert_eq!(r.selected, [0]);
        close(r.beta[0], 2.);
        close(r.loadings[0], if c.is_some() { 2_f64.sqrt() } else { 1. });
        let result = pdslasso(&x, &y, &d, c, cfg).unwrap();
        close(result.estimate, 1.5);
        assert_eq!(result.selected, [0, 1]);
        close(
            result.se,
            if c.is_some() {
                2_f64.sqrt() / 16.
            } else {
                1. / 16.
            },
        );
    }
}
#[test]
fn precision_and_bootstrap() {
    let x = design(5, 128);
    let mut y = x.predict(&[2., -1., 0., 0., 0.], 0.).unwrap();
    for (t, a) in y.iter_mut().zip(walsh(6, 128)) {
        *t += a
    }
    for precision in [Precision::Nodewise(0.1), Precision::Jm(0.1)] {
        let cfg = Inference {
            lambda: 0.1,
            precision,
            alpha: 0.05,
            draws: 499,
            seed: 99,
            threads: 1,
        };
        let a = debias(&x, &y, &[0, 1, 2], None, cfg).unwrap();
        let b = debias(&x, &y, &[0, 1, 2], None, Inference { threads: 3, ..cfg }).unwrap();
        let scale = if matches!(precision, Precision::Jm(_)) {
            0.9
        } else {
            1.
        };
        close(a[0].estimate, 1.9 + 0.1 * scale);
        close(a[0].precision[0].1, scale);
        close(a[0].se, scale * (1.01_f64 / 128.).sqrt());
        close((a[0].marginal[1] - a[0].estimate) / a[0].se, 1.959964);
        for (u, v) in a.iter().zip(b) {
            assert_eq!(u.simultaneous, v.simultaneous);
            assert!(u.simultaneous.unwrap()[1] > u.marginal[1])
        }
    }
}
#[test]
fn wide_sparse_nodewise() {
    let mut cols: Vec<_> = (1..=31).map(|k| walsh(k, 32)).collect();
    for i in 0..400 {
        let mut a = vec![0.; 32];
        a[i % 32] = 1.;
        cols.push(a)
    }
    let x = Csc::columns(&cols).unwrap();
    let mut y = walsh(1, 32);
    for (t, a) in y.iter_mut().zip(walsh(2, 32)) {
        *t += 0.4 * a
    }
    let cfg = Inference {
        lambda: 0.2,
        precision: Precision::Nodewise(0.1),
        alpha: 0.05,
        draws: 0,
        seed: 0,
        threads: 2,
    };
    let out = debias(&x, &y, &[0, 1], None, cfg).unwrap();
    close(out[0].estimate, 1.);
    close(out[1].estimate, 0.4);
    assert!(out[0].simultaneous.is_none());
}
#[test]
fn rejects_invalid_input() {
    assert!(Csc::new(2, vec![0, 2], vec![1, 1], vec![1., 2.]).is_err());
    let x = design(2, 8);
    let y = walsh(3, 8);
    for p in [
        Penalty::Mcp(1.),
        Penalty::Scad(2.),
        Penalty::Group(&[1], 0.),
        Penalty::Adaptive(&[1., -1.]),
    ] {
        assert!(path(&x, &y, Family::Gaussian, p, &[1.], Options::default()).is_err())
    }
    assert!(path(
        &x,
        &y,
        Family::Binomial,
        Penalty::Lasso,
        &[1.],
        Options::default()
    )
    .is_err());
    assert!(path(
        &x,
        &y,
        Family::Gaussian,
        Penalty::Lasso,
        &[1.],
        Options {
            max_iter: 0,
            ..Default::default()
        }
    )
    .is_err());
    assert!(rlasso(&x, &y, Some(&[1; 8]), Rigorous::default()).is_err());
    assert!(pdslasso(&x, &y, &[1.; 8], None, Rigorous::default()).is_err());
}
#[test]
fn kkt_reinstates_suppressed_predictor() {
    let a = walsh(1, 32);
    let b = walsh(2, 32);
    let y: Vec<_> = a.iter().zip(&b).map(|(u, v)| u - v).collect();
    let z = a.iter().zip(b).map(|(u, v)| u + v).collect();
    let x = Csc::columns(&[a, z]).unwrap();
    let f = fit(&x, &y, Penalty::Lasso, 0.1);
    assert_eq!((f.screened, f.reentries), (1, 1));
    close(f.beta[0], 1.7);
    close(f.beta[1], -0.8);
}
#[test]
fn nonconvex_family_paths() {
    let x = design(3, 128);
    let times: Vec<_> = (1..=128).rev().map(|i| i as f64).collect();
    let y: Vec<_> = (0..128)
        .map(|i| if (i % 2 == 0) ^ (i % 5 == 0) { 1. } else { 0. })
        .collect();
    for f in [
        Family::Gaussian,
        Family::Binomial,
        Family::Poisson,
        Family::Cox(&times),
    ] {
        for p in [Penalty::Scad(3.7), Penalty::Mcp(3.)] {
            let a = path(&x, &y, f, p, &[0.5, 0.1, 0.02], Options::default()).unwrap();
            assert!(a[2].beta[0] > 0.);
            assert!(a
                .windows(2)
                .all(|w| w[1].objective <= w[0].objective + 1e-10));
        }
    }
}

#[test]
fn crossfit_respects_cluster_boundaries() {
    let x = design(2, 256);
    let d = walsh(3, 256);
    let y: Vec<_> = d
        .iter()
        .zip(walsh(4, 256))
        .map(|(v, e)| 2. * v + e)
        .collect();
    let folds: Vec<_> = (0..256).map(|i| i / 128).collect();
    let clusters: Vec<_> = (0..256).map(|i| i / 2).collect();
    let cfg = Rigorous::default();
    let fit = crossfit(&x, &y, &d, &folds, Some(&clusters), cfg).unwrap();
    close(fit.estimate, 2.);
    let mut changed = y.clone();
    changed[0] += 1.;
    let other = crossfit(&x, &changed, &d, &folds, Some(&clusters), cfg).unwrap();
    close(other.outcome_residuals[0] - fit.outcome_residuals[0], 1.);
    let bad: Vec<_> = (0..256).map(|i| i % 2).collect();
    assert!(crossfit(&x, &y, &d, &bad, Some(&clusters), cfg).is_err());
    assert!(crossfit(&x, &y, &d, &[0; 256], None, cfg).is_err());
}
