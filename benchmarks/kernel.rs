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
    let row = words.by_ref().take(ptr[p]).collect::<Vec<_>>();
    let x = Csc::new(n, ptr, row, vec![1.; bytes.len() / 4 - 3 - p - n]).unwrap();
    let y: Vec<_> = words.map(|i| 2. * i as f64 - 1.).collect();
    for run in 0..10 {
        let start = Instant::now();
        let fit = black_box(
            path(
                &x,
                &y,
                Family::Gaussian,
                Penalty::ElasticNet(0.25),
                &[0.08],
                Options {
                    intercept: false,
                    screening: false,
                    tolerance: 1e-9,
                    ..Default::default()
                },
            )
            .unwrap(),
        );
        let seconds = start.elapsed().as_secs_f64();
        if run > 0 {
            println!("{} {} {:?}", seconds, fit[0].iterations, fit[0].beta)
        }
    }
}
