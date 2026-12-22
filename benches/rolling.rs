//! Rolling analytics benchmarks (A-04): beta, tracking error, and
//! information ratio over 1k and 10k observations at a 60-day window.

use analytics_kit::rolling::{
    rolling_beta, rolling_beta_heatmap, rolling_information_ratio, rolling_tracking_error,
};
use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};

const WINDOW: usize = 60;

/// Deterministic synthetic returns: a benchmark cycle plus an asset
/// with a beta tilt and its own cycle (no RNG dependency).
fn series(n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut asset = Vec::with_capacity(n);
    let mut benchmark = Vec::with_capacity(n);
    for i in 0..n {
        let t = i as f64;
        let b = (t * 0.01).sin() * 0.01 + (t * 0.003).cos() * 0.005;
        benchmark.push(b);
        asset.push(1.1 * b + (t * 0.017).sin() * 0.004);
    }
    (asset, benchmark)
}

fn bench_rolling(c: &mut Criterion) {
    let mut group = c.benchmark_group("rolling");
    for n in [1_000usize, 10_000] {
        let (asset, benchmark) = series(n);
        let inputs = (asset, benchmark);
        group.throughput(Throughput::Elements(n as u64));
        group.bench_with_input(BenchmarkId::new("beta", n), &inputs, |b, (a, m)| {
            b.iter(|| rolling_beta(black_box(a), black_box(m), black_box(WINDOW)))
        });
        group.bench_with_input(
            BenchmarkId::new("tracking_error", n),
            &inputs,
            |b, (a, m)| {
                b.iter(|| rolling_tracking_error(black_box(a), black_box(m), black_box(WINDOW)))
            },
        );
        group.bench_with_input(
            BenchmarkId::new("information_ratio", n),
            &inputs,
            |b, (a, m)| {
                b.iter(|| rolling_information_ratio(black_box(a), black_box(m), black_box(WINDOW)))
            },
        );
        // The heatmap stacks eight asset rows over the shared benchmark;
        // longer asset series exercise the common-prefix policy.
        let heatmap_assets: Vec<Vec<f64>> = (0..8).map(|k| series(n + k * 16).0).collect();
        let heatmap_refs: Vec<&[f64]> = heatmap_assets.iter().map(Vec::as_slice).collect();
        group.bench_with_input(
            BenchmarkId::new("beta_heatmap_8_assets", n),
            &(heatmap_refs, inputs.1.clone()),
            |b, (refs, m)| {
                b.iter(|| rolling_beta_heatmap(black_box(refs), black_box(m), black_box(WINDOW)))
            },
        );
    }
    group.finish();
}

criterion_group!(benches, bench_rolling);
criterion_main!(benches);
