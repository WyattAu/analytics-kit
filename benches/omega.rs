//! Omega surface benchmarks (A-06): 11 thresholds at 1k and 10k
//! observations.

use analytics_kit::omega::omega_surface;
use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};

/// Deterministic synthetic returns (no RNG dependency): the same shape
/// as the tail benchmark, spanning roughly [-0.04, 0.035].
fn returns(n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| {
            let t = i as f64;
            let shock = if i % 97 == 0 { -0.03 } else { 0.0 };
            (t * 0.013).sin() * 0.01 + (t * 0.041).cos() * 0.004 + 0.0005 + shock
        })
        .collect()
}

/// 11 thresholds across the sample support: from all-gains below the
/// minimum to all-losses above the maximum.
fn thresholds() -> Vec<f64> {
    (0..11).map(|i| -0.04 + 0.008 * i as f64).collect()
}

fn bench_omega(c: &mut Criterion) {
    let mut group = c.benchmark_group("omega");
    let grid = thresholds();
    for n in [1_000usize, 10_000] {
        let inputs = (returns(n), grid.clone());
        group.throughput(Throughput::Elements(n as u64));
        group.bench_with_input(
            BenchmarkId::new("omega_surface_11", n),
            &inputs,
            |b, (series, grid)| b.iter(|| omega_surface(black_box(series), black_box(grid))),
        );
    }
    group.finish();
}

criterion_group!(benches, bench_omega);
criterion_main!(benches);
