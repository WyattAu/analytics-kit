//! Momentum benchmarks (A-12): relative strength and rotation ranking
//! over 100 assets x 1k observations.

use analytics_kit::momentum::{relative_strength, rotation_rank};
use criterion::{black_box, criterion_group, criterion_main, Criterion, Throughput};

const ASSETS: usize = 100;
const OBSERVATIONS: usize = 1_000;
const WINDOW: usize = 60;

/// Deterministic positive price series (no RNG dependency): a common
/// benchmark cycle plus a per-asset phase and drift.
fn series(n: usize, phase: f64, drift: f64) -> Vec<f64> {
    (0..n)
        .map(|i| {
            let t = i as f64;
            100.0 * (1.0 + drift * t / n as f64) + (t * 0.05 + phase).sin() * 2.0
        })
        .collect()
}

fn bench_momentum(c: &mut Criterion) {
    let benchmark = series(OBSERVATIONS, 0.0, 0.1);
    let names: Vec<String> = (0..ASSETS).map(|i| format!("sector-{i:02}")).collect();
    let assets: Vec<Vec<f64>> = (0..ASSETS)
        .map(|i| {
            let phase = i as f64 * 0.1;
            let drift = (i as f64 - 50.0) / 500.0;
            series(OBSERVATIONS, phase, drift)
        })
        .collect();
    let refs: Vec<(&str, &[f64])> = names
        .iter()
        .zip(&assets)
        .map(|(name, prices)| (name.as_str(), prices.as_slice()))
        .collect();

    let mut group = c.benchmark_group("momentum");
    group.throughput(Throughput::Elements((ASSETS * OBSERVATIONS) as u64));
    group.bench_function("relative_strength", |b| {
        b.iter(|| {
            relative_strength(
                black_box(&assets[0]),
                black_box(&benchmark),
                black_box(WINDOW),
            )
        });
    });
    group.bench_function("rotation_rank", |b| {
        b.iter(|| rotation_rank(black_box(&refs), black_box(&benchmark), black_box(WINDOW)));
    });
    group.finish();
}

criterion_group!(benches, bench_momentum);
criterion_main!(benches);
