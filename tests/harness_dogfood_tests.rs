//! Golden fixtures via conformance-kit (N-02 dogfood): the harness loads
//! the estate.data fixture envelopes, reads expected values by path, and
//! compares under the fixture's documented tolerance. The stress,
//! attribution, and momentum cases use it end to end; the older cases
//! keep their direct loops until a refactor pass.
//!
//! Native-only: reads fixture JSON from disk, which wasmtime's default
//! WASI p1 runner has no preopen for (io-lanes 2026-12-13).
#![cfg(not(target_arch = "wasm32"))]

use std::path::PathBuf;

use conformance_kit::{compare_series, Fixture};
use serde_json::json;

use analytics_kit::attribution;
use analytics_kit::frontier;
use analytics_kit::momentum::relative_strength;
use analytics_kit::stress;

fn fixture(name: &str) -> Fixture {
    let mut p = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    p.push("tests/fixtures");
    p.push(name);
    Fixture::from_json_str(&std::fs::read_to_string(p).expect("fixture")).expect("envelope")
}

fn fixture_json(name: &str) -> serde_json::Value {
    let mut p = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    p.push("tests/fixtures");
    p.push(name);
    serde_json::from_str(&std::fs::read_to_string(p).expect("fixture")).expect("fixture json")
}

/// The crate's own N-02 harness (it can replay, conformance-kit cannot).
fn harness_fixture(name: &str) -> analytics_kit::fixtures::Fixture {
    let mut p = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    p.push("tests/fixtures");
    p.push(name);
    analytics_kit::fixtures::Fixture::from_json_str(&std::fs::read_to_string(p).expect("fixture"))
        .expect("envelope")
}

/// The crate's built-in historical scenarios, keyed by their stable
/// fixture name.
fn stress_builtin(name: &str) -> Option<stress::ScenarioSpec<'static>> {
    Some(match name {
        "gfc-2008" => stress::gfc_2008(),
        "gfc-2008-factor" => stress::gfc_2008_factor(),
        "covid-2020" => stress::covid_2020(),
        "covid-2020-factor" => stress::covid_2020_factor(),
        "rates-2022" => stress::rates_2022(),
        "rates-2022-factor" => stress::rates_2022_factor(),
        _ => return None,
    })
}

#[test]
fn stress_scenarios_are_pinned_and_replay_conformant() {
    let fx = harness_fixture("stress.json");
    // The scenario tables are pinned twice on purpose: the fixture holds
    // the python reference's copy, so silent drift in the Rust tables
    // fails here (NS-27).
    for scenario in fx.data()["scenarios"].as_array().expect("scenarios") {
        let name = scenario["name"].as_str().expect("name");
        let spec = stress_builtin(name).unwrap_or_else(|| panic!("no builtin {name}"));
        assert_eq!(spec.window, scenario["window"].as_str().unwrap(), "{name}");
        assert_eq!(
            spec.basis.as_str(),
            scenario["basis"].as_str().unwrap(),
            "{name}"
        );
        assert_eq!(
            spec.provenance.as_str(),
            scenario["provenance"].as_str().unwrap(),
            "{name}"
        );
        let assets: Vec<&str> = scenario["assets"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap())
            .collect();
        assert_eq!(spec.assets, assets.as_slice(), "{name}");
        let shocks: Vec<f64> = scenario["shocks"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        assert_eq!(spec.shocks.len(), shocks.len(), "{name}");
        for (actual, expected) in spec.shocks.iter().zip(&shocks) {
            assert!(
                (actual - expected).abs() <= 1e-9,
                "{name}: {actual} vs {expected}"
            );
        }
    }
    let report = fx
        .replay(|input| {
            let name = input["scenario"].as_str().expect("scenario");
            let spec = stress_builtin(name).expect("builtin scenario");
            let res = if let Some(holdings) = input.get("holdings") {
                let holdings: Vec<(&str, f64)> = holdings
                    .as_array()
                    .expect("holdings")
                    .iter()
                    .map(|h| (h[0].as_str().unwrap(), h[1].as_f64().unwrap()))
                    .collect();
                stress::replay_named(&holdings, &spec)?
            } else {
                let weights: Vec<f64> = input["weights"]
                    .as_array()
                    .expect("weights")
                    .iter()
                    .map(|v| v.as_f64().unwrap())
                    .collect();
                stress::replay(&weights, &spec)?
            };
            Ok::<_, stress::StressError>(json!({
                "portfolio_shock": res.portfolio_shock,
                "per_asset_contribution": res.per_asset_contribution,
                "worst_asset": res.worst_asset,
                "drawdown_class": res.drawdown_class.as_str(),
            }))
        })
        .expect("replay");
    assert!(
        report.is_fully_conformant(),
        "{report}: {:#?}",
        report.mismatches()
    );
    assert_eq!(report.cases(), 12, "{report}");
}

#[test]
fn brinson_fixture_replays_fully_conformant() {
    // N-02 harness path (the crate's own harness, not conformance-kit):
    // envelope -> replay -> tolerance compare. The expected values come
    // from examples/attribution_reference.py (an independent
    // implementation, NS-27), not from this crate.
    use analytics_kit::fixtures::Fixture as HarnessFixture;
    let mut p = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    p.push("tests/fixtures");
    p.push("brinson.json");
    let fx = HarnessFixture::from_json_str(&std::fs::read_to_string(p).expect("fixture"))
        .expect("envelope");
    let report = fx
        .replay(|input| {
            let vec_of = |k: &str| -> Vec<f64> {
                input[k]
                    .as_array()
                    .expect("array")
                    .iter()
                    .map(|v| v.as_f64().expect("f64"))
                    .collect()
            };
            let b = attribution::brinson(
                &vec_of("portfolio_weights"),
                &vec_of("benchmark_weights"),
                &vec_of("portfolio_returns"),
                &vec_of("benchmark_returns"),
            )?;
            Ok::<serde_json::Value, attribution::BrinsonError>(json!({
                "allocation": b.allocation,
                "selection": b.selection,
                "interaction": b.interaction,
                "total_active": b.total_active,
                "portfolio_return": b.portfolio_return,
                "benchmark_return": b.benchmark_return,
            }))
        })
        .expect("replay");
    assert!(
        report.is_fully_conformant(),
        "{report}: {:#?}",
        report.mismatches()
    );
    assert!(report.cases() >= 4, "{report}");
}

#[test]
fn momentum_matches_golden_fixture_spy_qqq_via_harness() {
    // the dogfood path: envelope -> path access -> tolerance compare
    let fx = fixture("momentum.json");
    let n = fx.field_f64(&["n_days"]).unwrap() as usize;
    let spy = fx.field_f64_array(&["spy_closes"]).unwrap();
    let qqq = fx.field_f64_array(&["qqq_closes"]).unwrap();
    let expected = fx.field_f64_array(&["expected_momentum"]).unwrap();
    let actual = relative_strength(&spy, &qqq, n);
    let outcomes = compare_series(&expected, &actual, 1e-12);
    let failed: Vec<_> = outcomes.iter().filter(|c| !c.passed).collect();
    assert!(
        failed.is_empty(),
        "{} of {} points diverged: {:?}",
        failed.len(),
        outcomes.len(),
        failed.first()
    );
}

#[test]
fn frontier_fixture_replays_fully_conformant() {
    // N-02 harness path: envelope -> replay -> tolerance compare. The
    // expected values come from examples/frontier_reference.py (an
    // independent implementation, NS-27), not from this crate.
    use analytics_kit::fixtures::Fixture as HarnessFixture;
    let mut p = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    p.push("tests/fixtures");
    p.push("frontier.json");
    let fx = HarnessFixture::from_json_str(&std::fs::read_to_string(p).expect("fixture"))
        .expect("envelope");
    let report = fx
        .replay(|input| {
            let vec_of = |k: &str| -> Vec<f64> {
                input[k]
                    .as_array()
                    .expect("array")
                    .iter()
                    .map(|v| v.as_f64().expect("f64"))
                    .collect()
            };
            let mu = vec_of("mu");
            let cov: Vec<Vec<f64>> = input["cov"]
                .as_array()
                .expect("cov")
                .iter()
                .map(|row| {
                    row.as_array()
                        .expect("row")
                        .iter()
                        .map(|v| v.as_f64().expect("f64"))
                        .collect()
                })
                .collect();
            let n_points = input["n_points"].as_u64().expect("n_points") as usize;
            let rf = input["rf"].as_f64().expect("rf");
            let points = frontier::frontier_points(&mu, &cov, n_points)?;
            let weights = frontier::tangency_weights(&mu, &cov, rf)?;
            let sharpe = frontier::max_sharpe(&mu, &cov, rf)?;
            Ok::<serde_json::Value, frontier::FrontierError>(json!({
                "points": points
                    .iter()
                    .map(|&(risk, ret)| json!([risk, ret]))
                    .collect::<Vec<_>>(),
                "tangency_weights": weights,
                "max_sharpe": sharpe,
            }))
        })
        .expect("replay");
    assert!(
        report.is_fully_conformant(),
        "{report}: {:#?}",
        report.mismatches()
    );
    assert!(report.cases() >= 5, "{report}");
}

#[test]
fn fixture_envelope_shape() {
    let raw = fixture_json("drawdown-basic.json");
    assert_eq!(raw["fmt"], json!("estate.data"));
    assert_eq!(raw["kind"], json!("quant.fixture.v1"));
}
