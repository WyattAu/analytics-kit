//! Holdings overlap benchmark (A-11): 50 portfolios x 100 holdings.
//!
//! Builds both matrices over the same deterministic universe (400 tickers,
//! each portfolio holding 100 distinct names with pseudo-random weights);
//! throughput is reported in matrix cells.

use analytics_kit::overlap::{jaccard_matrix, overlap_matrix, Holdings};
use criterion::{black_box, criterion_group, criterion_main, Criterion, Throughput};

const PORTFOLIOS: usize = 50;
const HOLDINGS: usize = 100;

/// Deterministic universe: portfolio `p` holds tickers
/// `(7p + h) mod 400` for `h` in `0..100` (distinct within a portfolio)
/// with weights in `[1.0, 10.7]`.
fn universe() -> Vec<Holdings> {
    (0..PORTFOLIOS)
        .map(|p| {
            (0..HOLDINGS)
                .map(|h| {
                    let ticker = alloc_ticker((p * 7 + h) % 400);
                    let weight = 1.0 + ((p * 101 + h * 17) % 97) as f64 / 10.0;
                    (ticker, weight)
                })
                .collect()
        })
        .collect()
}

fn alloc_ticker(i: usize) -> String {
    format!("T{i:03}")
}

fn bench_overlap(c: &mut Criterion) {
    let portfolios = universe();
    let mut group = c.benchmark_group("overlap");
    group.throughput(Throughput::Elements((PORTFOLIOS * PORTFOLIOS) as u64));
    group.bench_function("weighted-50x100", |b| {
        b.iter(|| black_box(overlap_matrix(black_box(&portfolios)).expect("valid universe")));
    });
    group.bench_function("jaccard-50x100", |b| {
        b.iter(|| black_box(jaccard_matrix(black_box(&portfolios)).expect("valid universe")));
    });
    group.finish();
}

criterion_group!(benches, bench_overlap);
criterion_main!(benches);
