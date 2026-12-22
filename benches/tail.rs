//! Tail-risk benchmarks (A-05): Cornish-Fisher VaR and ES at 1k and 10k
//! observations, 95% confidence.

use analytics_kit::tail::{cornish_fisher_var, historical_var};
use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};

/// Deterministic synthetic returns with skew and fat tails (no RNG
/// dependency): a cycle plus a sparse negative shock.
fn returns(n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| {
            let t = i as f64;
            let shock = if i % 97 == 0 { -0.03 } else { 0.0 };
            (t * 0.013).sin() * 0.01 + (t * 0.041).cos() * 0.004 + 0.0005 + shock
        })
        .collect()
}

fn bench_tail(c: &mut Criterion) {
    let mut group = c.benchmark_group("tail");
    for n in [1_000usize, 10_000] {
        let series = returns(n);
        group.throughput(Throughput::Elements(n as u64));
        group.bench_with_input(
            BenchmarkId::new("cornish_fisher_var_95", n),
            &series,
            |b, series| b.iter(|| cornish_fisher_var(black_box(series), black_box(0.95))),
        );
        group.bench_with_input(
            BenchmarkId::new("historical_var_95", n),
            &series,
            |b, series| b.iter(|| historical_var(black_box(series), black_box(0.95))),
        );
    }
    group.finish();
}

criterion_group!(benches, bench_tail);
criterion_main!(benches);
