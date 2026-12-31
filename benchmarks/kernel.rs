use hdmlasso_core::*;
use std::{hint::black_box, time::Instant};

fn main() {
    let bytes = std::fs::read(std::env::args().nth(1).unwrap()).unwrap();
    let mut words = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|a| u32::from_le_bytes(*a) as usize);
    let n = words.next().unwrap();
    let p = words.next().unwrap();
    let ptr = words.by_ref().take(p + 1).collect::<Vec<_>>();
    let nnz = ptr[p];
    let row = words.take(nnz).collect::<Vec<_>>();
    let mut numbers = bytes[4 * (3 + p + nnz)..]
        .as_chunks::<8>()
        .0
        .iter()
        .map(|a| f64::from_le_bytes(*a));
    let x = Csc::new(n, ptr, row, numbers.by_ref().take(nnz).collect()).unwrap();
    let y = numbers.collect::<Vec<_>>();
    let options = Options {
        intercept: false,
        screening: false,
        tolerance: 1e-12,
        ..Default::default()
    };
    let parallel = std::env::args().nth(2).is_some();
    for run in 0..10 {
        let start = Instant::now();
        let fit = black_box(if parallel {
            block_elastic_net(&x, &y, 0.25, 0.0006, options.tolerance, options.max_iter, 8).unwrap()
        } else {
            path(
                &x,
                &y,
                Family::Gaussian,
                Penalty::ElasticNet(0.25),
                &[0.0006],
                options,
            )
            .unwrap()
            .remove(0)
        });
        let seconds = start.elapsed().as_secs_f64();
        if run > 0 {
            println!("{} {} {:?}", seconds, fit.iterations, fit.beta);
        }
    }
}
