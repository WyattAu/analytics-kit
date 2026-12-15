//! Brinson attribution benchmark (A-09): 100 sectors x 1k valuations.
//!
//! One iteration is 1 000 Brinson-Fachler valuations of a 100-sector
//! portfolio, i.e. 100 000 sector terms; throughput is reported in
//! sector terms per second.

use analytics_kit::attribution::brinson;
use criterion::{black_box, criterion_group, criterion_main, Criterion, Throughput};

const SECTORS: usize = 100;
const VALUATIONS: usize = 1_000;

/// Deterministic share vector (no RNG dependency), normalised to 1.
fn shares(n: usize, phase: f64) -> Vec<f64> {
    let raw: Vec<f64> = (0..n)
        .map(|i| 1.0 + (i as f64 * phase).sin().abs())
        .collect();
    let total: f64 = raw.iter().sum();
    raw.iter().map(|w| w / total).collect()
}

fn bench_attribution(c: &mut Criterion) {
    let weights = shares(SECTORS, 0.37);
    let benchmark_weights = shares(SECTORS, 0.61);
    let returns: Vec<f64> = (0..SECTORS)
        .map(|i| (i as f64 * 0.017).sin() * 0.05)
        .collect();
    let benchmark_returns: Vec<f64> = (0..SECTORS)
        .map(|i| (i as f64 * 0.013).cos() * 0.04)
        .collect();

    let mut group = c.benchmark_group("attribution");
    group.throughput(Throughput::Elements((SECTORS * VALUATIONS) as u64));
    group.bench_function("brinson-100-sectors-x-1k-valuations", |b| {
        b.iter(|| {
            for _ in 0..VALUATIONS {
                black_box(
                    brinson(
                        black_box(&weights),
                        black_box(&benchmark_weights),
                        black_box(&returns),
                        black_box(&benchmark_returns),
                    )
                    .expect("finite"),
                );
            }
        });
    });
    group.finish();
}

criterion_group!(benches, bench_attribution);
criterion_main!(benches);
