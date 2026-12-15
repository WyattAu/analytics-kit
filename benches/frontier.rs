//! Efficient frontier benchmark (A-10): 50 assets, 100 frontier points.
//!
//! One iteration solves the two Merton systems (`Σx = 1`, `Σx = μ`) and
//! evaluates 100 sampled points on a deterministic SPD covariance;
//! throughput is reported in frontier points per second.

use analytics_kit::frontier::frontier_points;
use criterion::{black_box, criterion_group, criterion_main, Criterion, Throughput};

const ASSETS: usize = 50;
const POINTS: usize = 100;

/// Deterministic SPD system: `Σ = L L′ + 0.05 I` with `L` lower
/// triangular, and a spread mean vector.
fn system() -> (Vec<f64>, Vec<Vec<f64>>) {
    let l: Vec<Vec<f64>> = (0..ASSETS)
        .map(|i| {
            (0..ASSETS)
                .map(|j| {
                    if j <= i {
                        0.02 * ((i * 7 + j * 13) as f64 * 0.1).sin()
                    } else {
                        0.0
                    }
                })
                .collect()
        })
        .collect();
    let cov: Vec<Vec<f64>> = (0..ASSETS)
        .map(|i| {
            (0..ASSETS)
                .map(|j| {
                    let s: f64 = (0..=i.min(j)).map(|k| l[i][k] * l[j][k]).sum();
                    s + if i == j { 0.05 } else { 0.0 }
                })
                .collect()
        })
        .collect();
    let mu: Vec<f64> = (0..ASSETS)
        .map(|i| 0.001 + 0.0002 * (i as f64 * 0.37).sin())
        .collect();
    (mu, cov)
}

fn bench_frontier(c: &mut Criterion) {
    let (mu, cov) = system();
    let mut group = c.benchmark_group("frontier");
    group.throughput(Throughput::Elements(POINTS as u64));
    group.bench_function("50-assets-100-points", |b| {
        b.iter(|| {
            black_box(frontier_points(black_box(&mu), black_box(&cov), POINTS).expect("SPD system"))
        });
    });
    group.finish();
}

criterion_group!(benches, bench_frontier);
criterion_main!(benches);
