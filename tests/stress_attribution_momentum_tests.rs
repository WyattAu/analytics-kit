//! Golden fixtures for the stress, attribution, and momentum modules.
//! The 2022 shock window and the SPY/QQQ momentum series come from the
//! real estate tapes; the Brinson case is the textbook two-sector
//! worked example.

use std::path::PathBuf;

use serde_json::json;

use analytics_kit::attribution;
use analytics_kit::momentum::relative_strength;
use analytics_kit::stress;

fn fixture(name: &str) -> serde_json::Value {
    let mut p = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    p.push("tests/fixtures");
    p.push(name);
    serde_json::from_str(&std::fs::read_to_string(p).expect("fixture")).expect("fixture json")
}

#[test]
fn stress_replays_golden_scenarios() {
    let fx = fixture("stress.json");
    for case in fx["data"]["cases"].as_array().unwrap() {
        let weights: Vec<f64> = case["weights"].as_array().unwrap()
            .iter().map(|v| v.as_f64().unwrap()).collect();
        let shocks: Vec<f64> = case["shocks"].as_array().unwrap()
            .iter().map(|v| v.as_f64().unwrap()).collect();
        let res = stress::replay(&weights, &shocks).expect("replay");
        let expected = &case["expected_portfolio_shock"];
        assert!(
            (res.portfolio_shock - expected.as_f64().unwrap()).abs() < 1e-12,
            "{}: {} vs {}", case["name"], res.portfolio_shock, expected
        );
        for (a, e) in res.contributions.iter().zip(case["expected_contributions"].as_array().unwrap()) {
            assert!((a - e.as_f64().unwrap()).abs() < 1e-12);
        }
    }
}

#[test]
fn brinson_matches_textbook_example() {
    let fx = fixture("brinson.json");
    let d = &fx["data"];
    let b = attribution::brinson(
        &d["portfolio_weights"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect::<Vec<_>>(),
        &d["benchmark_weights"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect::<Vec<_>>(),
        &d["portfolio_returns"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect::<Vec<_>>(),
        &d["benchmark_returns"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect::<Vec<_>>(),
    )
    .expect("brinson");
    let e = &d["expected"];
    assert!((b.allocation - e["allocation"].as_f64().unwrap()).abs() < 1e-12);
    assert!((b.selection - e["selection"].as_f64().unwrap()).abs() < 1e-12);
    assert!((b.interaction - e["interaction"].as_f64().unwrap()).abs() < 1e-12);
    assert!((b.total_active - e["total_active"].as_f64().unwrap()).abs() < 1e-12);
    // the three effects must sum to total active
    assert!((b.allocation + b.selection + b.interaction - b.total_active).abs() < 1e-12);
}

#[test]
fn momentum_matches_golden_fixture_spy_qqq() {
    let fx = fixture("momentum.json");
    let n = fx["data"]["n_days"].as_u64().unwrap() as usize;
    let spy: Vec<f64> = fx["data"]["spy_closes"].as_array().unwrap()
        .iter().map(|v| v.as_f64().unwrap()).collect();
    let qqq: Vec<f64> = fx["data"]["qqq_closes"].as_array().unwrap()
        .iter().map(|v| v.as_f64().unwrap()).collect();
    let expected: Vec<f64> = fx["data"]["expected_momentum"].as_array().unwrap()
        .iter().map(|v| v.as_f64().unwrap()).collect();
    let rs = relative_strength(&spy, &qqq, n);
    assert_eq!(rs.len(), expected.len());
    for (e, a) in expected.iter().zip(&rs) {
        assert!((e - a).abs() < 1e-12, "{e} vs {a}");
    }
}
