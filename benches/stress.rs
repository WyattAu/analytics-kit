//! Stress replay benchmark (A-08): 100 assets x 3 scenarios x 1k
//! portfolios.
//!
//! One iteration replays three 100-asset scenarios against one thousand
//! 100-asset portfolios, i.e. 300 000 weight-shock terms; throughput is
//! reported in terms per second.

use analytics_kit::stress::{replay, Provenance, ScenarioSpec, ShockBasis};
use criterion::{black_box, criterion_group, criterion_main, Criterion, Throughput};

const ASSETS: usize = 100;
const PORTFOLIOS: usize = 1_000;
const SCENARIOS: usize = 3;

/// Deterministic positive share vector (no RNG dependency), normalised
/// to one.
fn shares(phase: f64) -> Vec<f64> {
    let raw: Vec<f64> = (0..ASSETS)
        .map(|i| 1.0 + (i as f64 * phase).sin().abs())
        .collect();
    let total: f64 = raw.iter().sum();
    raw.iter().map(|w| w / total).collect()
}

fn bench_stress(c: &mut Criterion) {
    let names: Vec<String> = (0..ASSETS).map(|i| format!("A{i}")).collect();
    let name_refs: Vec<&str> = names.iter().map(String::as_str).collect();
    let shocks: Vec<Vec<f64>> = (0..SCENARIOS)
        .map(|s| {
            (0..ASSETS)
                .map(|i| -0.5 * ((i + s) as f64 * 0.01).sin().abs())
                .collect()
        })
        .collect();
    let specs: Vec<ScenarioSpec<'_>> = shocks
        .iter()
        .map(|shocks| ScenarioSpec {
            name: "bench",
            window: "2020-01-01..2020-12-31",
            source: "synthetic benchmark data",
            basis: ShockBasis::Asset,
            provenance: Provenance::Approximate,
            assets: &name_refs,
            shocks,
        })
        .collect();
    let portfolios: Vec<Vec<f64>> = (0..PORTFOLIOS)
        .map(|p| shares(0.1 + p as f64 * 0.001))
        .collect();

    let mut group = c.benchmark_group("stress");
    group.throughput(Throughput::Elements(
        (ASSETS * SCENARIOS * PORTFOLIOS) as u64,
    ));
    group.bench_function("100-assets-x-3-scenarios-x-1k-portfolios", |b| {
        b.iter(|| {
            for spec in &specs {
                for weights in &portfolios {
                    black_box(replay(black_box(weights), black_box(spec)).expect("finite weights"));
                }
            }
        });
    });
    group.finish();
}

criterion_group!(benches, bench_stress);
criterion_main!(benches);
