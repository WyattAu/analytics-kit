//! Style-box benchmarks (A-07): 1k classifications, absolute
//! (threshold) and set-relative (terciles).

use analytics_kit::stylebox::{classify, style_cells, Loadings};
use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};

/// Deterministic synthetic loadings (no RNG dependency): a market beta
/// near 1 with size/value tilts sweeping the full range.
fn loadings(n: usize) -> Vec<Loadings> {
    (0..n)
        .map(|i| {
            let t = i as f64;
            Loadings::new(
                0.9 + 0.2 * (t * 0.011).sin(),
                1.2 * (t * 0.037).cos(),
                1.2 * (t * 0.023).sin(),
            )
            .expect("finite")
        })
        .collect()
}

fn bench_stylebox(c: &mut Criterion) {
    let mut group = c.benchmark_group("stylebox");
    let set = loadings(1_000);
    let pairs: Vec<(f64, f64)> = set.iter().map(|l| (l.size(), l.value())).collect();
    group.throughput(Throughput::Elements(set.len() as u64));
    group.bench_function(BenchmarkId::new("classify", set.len()), |b| {
        b.iter(|| {
            for l in &set {
                black_box(classify(black_box(l)));
            }
        });
    });
    group.bench_function(BenchmarkId::new("terciles", set.len()), |b| {
        b.iter(|| style_cells(black_box(&pairs)).expect("finite"));
    });
    group.finish();
}

criterion_group!(benches, bench_stylebox);
criterion_main!(benches);
