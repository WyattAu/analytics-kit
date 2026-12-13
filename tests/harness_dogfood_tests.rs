//! Golden fixtures via conformance-kit (N-02 dogfood): the harness loads
//! the estate.data fixture envelopes, reads expected values by path, and
//! compares under the fixture's documented tolerance. The stress,
//! attribution, and momentum cases use it end to end; the older cases
//! keep their direct loops until a refactor pass.

use std::path::PathBuf;

use conformance_kit::{compare_series, Fixture};
use serde_json::json;

use analytics_kit::attribution;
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

#[test]
fn stress_replays_golden_scenarios() {
    let raw = fixture_json("stress.json");
    for case in raw["data"]["cases"].as_array().unwrap() {
        let weights: Vec<f64> = case["weights"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        let shocks: Vec<f64> = case["shocks"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        let res = stress::replay(&weights, &shocks).expect("replay");
        let expected = case["expected_portfolio_shock"].as_f64().unwrap();
        assert!(
            (res.portfolio_shock - expected).abs() < 1e-12,
            "{}",
            case["name"]
        );
        for (a, e) in res
            .contributions
            .iter()
            .zip(case["expected_contributions"].as_array().unwrap())
        {
            assert!((a - e.as_f64().unwrap()).abs() < 1e-12);
        }
    }
}

#[test]
fn brinson_matches_textbook_example() {
    let raw = fixture_json("brinson.json");
    let d = &raw["data"];
    let vec_of = |k: &str| -> Vec<f64> {
        d[k].as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect()
    };
    let b = attribution::brinson(
        &vec_of("portfolio_weights"),
        &vec_of("benchmark_weights"),
        &vec_of("portfolio_returns"),
        &vec_of("benchmark_returns"),
    )
    .expect("brinson");
    let e = &d["expected"];
    assert!((b.allocation - e["allocation"].as_f64().unwrap()).abs() < 1e-12);
    assert!((b.selection - e["selection"].as_f64().unwrap()).abs() < 1e-12);
    assert!((b.interaction - e["interaction"].as_f64().unwrap()).abs() < 1e-12);
    assert!((b.total_active - e["total_active"].as_f64().unwrap()).abs() < 1e-12);
    assert!((b.allocation + b.selection + b.interaction - b.total_active).abs() < 1e-12);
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
fn fixture_envelope_shape() {
    let raw = fixture_json("drawdown-basic.json");
    assert_eq!(raw["fmt"], json!("estate.data"));
    assert_eq!(raw["kind"], json!("quant.fixture.v1"));
}
