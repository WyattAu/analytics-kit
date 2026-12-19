//! A-12 momentum golden-fixture replay (N-02, NS-27).
//!
//! `tests/fixtures/momentum-rotation.json` carries an independent
//! Python reference (`examples/momentum_reference.py`) for relative
//! strength, the momentum signal, and rotation ranking. The fixture is
//! embedded with `include_str!` so this test binary also runs under
//! wasmtime (`wasm32-wasip1`) with no preopened filesystem.
#![cfg(feature = "json")]

use std::collections::BTreeMap;

use analytics_kit::fixtures::Fixture;
use analytics_kit::momentum::{momentum_signal, relative_strength, rotation_rank};
use serde_json::{json, Value};

const MOMENTUM_FIXTURE: &str = include_str!("fixtures/momentum-rotation.json");

#[test]
fn momentum_reference_replays_at_100_percent() {
    let fixture = Fixture::from_json_str(MOMENTUM_FIXTURE).expect("momentum fixture envelope");
    let report = fixture
        .replay(|input| {
            let assets: BTreeMap<String, Vec<f64>> =
                serde_json::from_value(input["assets"].clone())
                    .map_err(|err| format!("assets: {err}"))?;
            let benchmark: Vec<f64> = serde_json::from_value(input["benchmark"].clone())
                .map_err(|err| format!("benchmark: {err}"))?;
            let window = input["window"].as_u64().expect("window") as usize;
            let refs: Vec<(&str, &[f64])> = assets
                .iter()
                .map(|(name, prices)| (name.as_str(), prices.as_slice()))
                .collect();
            let strength: BTreeMap<&str, Vec<f64>> = assets
                .iter()
                .map(|(name, prices)| {
                    (name.as_str(), relative_strength(prices, &benchmark, window))
                })
                .collect();
            let signals: BTreeMap<&str, f64> = assets
                .iter()
                .map(|(name, prices)| (name.as_str(), momentum_signal(prices, &benchmark, window)))
                .collect();
            let ranking: Vec<Value> = rotation_rank(&refs, &benchmark, window)
                .into_iter()
                .map(|(name, score)| json!([name, score]))
                .collect();
            Ok::<Value, String>(json!({
                "relative_strength": strength,
                "signal": signals,
                "ranking": ranking,
            }))
        })
        .expect("replay");
    assert!(
        report.is_fully_conformant(),
        "{report}: {:#?}",
        report.mismatches()
    );
    assert_eq!(report.conformance_pct(), 100.0, "{report}");
    assert_eq!(report.cases(), 8);
    assert!(report.comparisons() > 0);
}

#[test]
fn momentum_ranking_is_deterministic_for_equal_scores() {
    let benchmark = [100.0, 101.0, 102.0];
    let same = [10.0, 11.0, 12.0];
    let assets = [("zeta", &same[..]), ("alpha", &same[..])];
    let ranking = rotation_rank(&assets, &benchmark, 2);
    assert_eq!(ranking[0].0, "alpha");
    assert_eq!(ranking[1].0, "zeta");
    assert_eq!(ranking[0].1, ranking[1].1);
}

#[test]
fn momentum_nan_propagates_and_zero_denominator_is_defined() {
    // NS-23: a NaN in the window propagates, it is never replaced.
    let with_nan = [100.0, f64::NAN, 102.0, 103.0];
    let benchmark = [100.0, 101.0, 102.0, 103.0];
    let series = relative_strength(&with_nan, &benchmark, 1);
    assert_eq!(series.len(), 3);
    assert!(series[0].is_nan());
    assert!(series[1].is_nan());
    assert_eq!(series[2], 0.0);
    // L-1: a zero benchmark denominator is 0.0, never infinity.
    let zero_base = [100.0, 101.0, 102.0];
    let benchmark = [0.0, 101.0, 102.0];
    assert_eq!(relative_strength(&zero_base, &benchmark, 2), vec![0.0]);
}
