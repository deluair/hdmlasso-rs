use hdmlasso_core::*;

#[test]
fn complete_cases_and_invalid_fields() {
    let names = ["y", "x"];
    let csv = Table::csv(
        &b"junk,x,y\nother,1,2\nzz, NA,2\n,4,NaN\n,5,6\n"[..],
        &names,
    )
    .unwrap();
    let json = Table::json(
        &br#"[{"y":2,"x":"1"},{"x":null,"y":2},{"x":4},{"y":6,"x":5}]"#[..],
        &names,
    )
    .unwrap();
    assert_eq!(csv.columns, json.columns);
    assert_eq!(csv.columns, [vec![2., 6.], vec![1., 5.]]);
    assert_eq!((csv.dropped, json.dropped), (2, 2));
    for input in [
        "x,y\n1,inf",
        "x,y\n1,bad",
        "x,y\n1",
        "x,x,y\n1,2,3",
        "x,y\n,",
    ] {
        assert!(Table::csv(input.as_bytes(), &names).is_err());
    }
    assert!(Table::json(&br#"[{"x":1,"y":true}]"#[..], &names).is_err());
}

#[test]
fn redundant_controls_and_identification() {
    let c = vec![1., 2., 1., 2., 1., 2., 1., 2.];
    let x = Csc::columns(&[vec![0.1; 8], c.clone(), c.iter().map(|a| 1e6 * a).collect()]).unwrap();
    let d = [0., 0., 1., 1., 0., 0., 1., 1.];
    let y = [0., 1., 2., 3., 1., 2., 3., 4.];
    let fit = |ids: &[usize], v| treatment_refit(&x, &y, &d, ids, None, v).unwrap();
    let full = fit(&[0, 1, 2], Variance::Hc3);
    assert_eq!(full.rank, 3);
    assert!((full.estimate - 2.).abs() < 1e-12);
    assert!((full.se - fit(&[1], Variance::Hc3).se).abs() < 1e-12);
    assert!((full.max_leverage - 3. / 8.).abs() < 1e-12);
    assert!(treatment_refit(&x, &y, &c, &[1], None, Variance::Hc0).is_err());
    assert_eq!(fit(&[], Variance::Hc0).rank, 2);
    assert_eq!(fit(&[0], Variance::Hc0).rank, 2);
    assert_eq!(fit(&[1], Variance::Hac(0)).se, fit(&[1], Variance::Hc0).se);
    let boot = Variance::Bootstrap {
        draws: 10000,
        seed: 7,
    };
    let se = fit(&[1], boot).se;
    assert_eq!(se, fit(&[1], boot).se);
    assert!((se / fit(&[1], Variance::Hc0).se - 1.).abs() < 0.03);
}

#[test]
fn leverage_guards() {
    let x = Csc::columns(&[vec![1., 0., 0., 0., 0., 0.]]).unwrap();
    let y = [1., 2., 1., 3., 4., 3.];
    let d = [0., 1., 0., 1., 0., 1.];
    let ids = [1, 1, 2, 2, 3, 3];
    for v in [Variance::Crv2, Variance::Crv3] {
        assert!(treatment_refit(&x, &y, &d, &[0], Some(&ids), v).is_err());
    }
    for v in [
        Variance::Hc2,
        Variance::Hc3,
        Variance::Hac(6),
        Variance::Cr0,
        Variance::Bootstrap { draws: 1, seed: 42 },
    ] {
        assert!(treatment_refit(&x, &y, &d, &[0], None, v).is_err());
    }
}

#[test]
fn independent_blocks_match_unscreened_path() {
    let x = Csc::columns(&[
        vec![0., 0., 0., 0., 3., -2., 1.],
        vec![1., 0., 2., 0., 0., 0., 0.],
        vec![0.; 7],
        vec![0., 1., 2., 1., 0., 0., 0.],
        vec![0., 0., 0., 0., 1., 2., 0.],
    ])
    .unwrap();
    let y = [1., 2., 3., 4., 5., 6., 7.];
    let cfg = Options {
        intercept: false,
        screening: false,
        tolerance: 1e-13,
        ..Default::default()
    };
    for alpha in [0., 0.25, 1.] {
        let reference = path(
            &x,
            &y,
            Family::Gaussian,
            Penalty::ElasticNet(alpha),
            &[0.1],
            cfg,
        )
        .unwrap();
        for threads in [1, 3] {
            let fit = block_elastic_net(&x, &y, alpha, 0.1, cfg.tolerance, cfg.max_iter, threads)
                .unwrap();
            assert!((fit.objective - reference[0].objective).abs() < 1e-12);
            assert!(fit.stationarity < 1e-12 && reference[0].stationarity < 1e-12);
            for (a, b) in fit.beta.iter().zip(&reference[0].beta) {
                assert!((a - b).abs() < 1e-12);
            }
        }
    }
    assert!(block_elastic_net(&x, &y, 0.5, 0.1, 1e-12, 1, 2).is_err());
}
