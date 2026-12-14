//! N-02 harness tests: record reference outputs, replay them, report
//! conformance. The expected values come from the existing golden
//! fixtures (independent reference implementations), never from the
//! functions under test (NUMERIC-STANDARD NS-27).
#![cfg(all(feature = "json", not(target_arch = "wasm32")))]

use std::path::PathBuf;

use analytics_kit::fixtures::{
    ConformanceReport, Fixture, FixtureError, Outcome, Reference, Tolerance,
};
use analytics_kit::stylebox::Loadings;
use proptest::prelude::*;
use serde_json::{json, Value};

fn fixture_json(name: &str) -> Value {
    let mut p = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    p.push("tests/fixtures");
    p.push(name);
    serde_json::from_str(&std::fs::read_to_string(p).expect("fixture")).expect("fixture json")
}

/// Replay a recorded fixture and require 100% conformance.
fn assert_fully_conformant(report: &ConformanceReport) {
    assert!(
        report.is_fully_conformant(),
        "{report}: {:#?}",
        report.mismatches()
    );
    assert_eq!(report.conformance(), 1.0, "{report}");
    assert_eq!(report.conformance_pct(), 100.0, "{report}");
    assert!(report.meets(1.0), "{report}");
}

#[test]
fn hhi_recorded_fixture_reports_100_percent() {
    let reference = fixture_json("hhi-basic.json");
    let cases = reference["data"]["cases"].as_array().expect("cases");
    let mut recorder = Fixture::record("hhi-basic", Reference::new("python-reference", "1"))
        .tolerance(Tolerance::EXACT);
    for case in cases {
        recorder = recorder.case(
            case["name"].as_str().expect("case name"),
            case["weights_bp"].clone(),
            case["expected_hhi"].clone(),
        );
    }
    // record -> serialize -> parse -> replay: the full harness path
    let text = recorder.to_json_string();
    let fx = Fixture::from_json_str(&text).expect("recorded fixture parses");
    let report = fx
        .replay(|input| {
            let weights: Vec<i64> = serde_json::from_value(input.clone()).expect("weights");
            analytics_kit::concentration::hhi(&weights).map(Value::from)
        })
        .expect("replay");
    assert_eq!(report.cases(), cases.len());
    assert_eq!(report.comparisons(), cases.len());
    assert_fully_conformant(&report);
}

#[test]
fn drawdown_recorded_fixture_reports_100_percent() {
    let reference = fixture_json("drawdown-basic.json");
    let expected = json!({
        "max_drawdown": reference["data"]["expected_max_drawdown"].clone(),
        "underwater": reference["data"]["expected_underwater"].clone(),
        "recovery_index": reference["data"]["expected_recovery_index"].clone(),
    });
    let fx = Fixture::record("drawdown-basic", Reference::new("python-reference", "1"))
        // the reference underwater values are rounded to 10 decimals;
        // the combined form covers both near-zero and the rounding
        .tolerance(Tolerance::new(1e-12, 1e-9))
        .case("basic", reference["data"]["input_prices"].clone(), expected)
        .build();
    let report = fx
        .replay(|input| {
            let prices: Vec<f64> = serde_json::from_value(input.clone()).expect("prices");
            let dd = analytics_kit::drawdown::analyze(&prices);
            let underwater: Vec<f64> = dd.underwater.iter().map(|u| u.fraction).collect();
            Ok::<Value, std::convert::Infallible>(json!({
                "max_drawdown": dd.max_drawdown,
                "underwater": underwater,
                "recovery_index": dd.recovery_index,
            }))
        })
        .expect("replay");
    // 1 max-DD + 10 underwater points + 1 recovery index
    assert_eq!(report.comparisons(), 12);
    assert_fully_conformant(&report);
}

#[test]
fn rolling_windowed_fixture_reports_100_percent() {
    let raw = fixture_json("rolling-windowed.json");
    let fx = Fixture::from_value(&raw).expect("envelope");
    let cases = raw["data"]["cases"].as_array().expect("cases").len();
    let report = fx
        .replay(|input| {
            let asset: Vec<f64> = serde_json::from_value(input["asset"].clone()).expect("asset");
            let benchmark: Vec<f64> =
                serde_json::from_value(input["benchmark"].clone()).expect("benchmark");
            let window = input["window"].as_u64().expect("window") as usize;
            Ok::<Value, std::convert::Infallible>(json!({
                "beta": analytics_kit::rolling::rolling_beta(&asset, &benchmark, window),
                "tracking_error_annual":
                    analytics_kit::rolling::rolling_tracking_error(&asset, &benchmark, window),
                "information_ratio":
                    analytics_kit::rolling::rolling_information_ratio(&asset, &benchmark, window),
            }))
        })
        .expect("replay");
    assert_eq!(report.cases(), cases);
    assert_fully_conformant(&report);
}

#[test]
fn cornish_fisher_fixture_reports_100_percent() {
    let raw = fixture_json("tail-cornish-fisher.json");
    let fx = Fixture::from_value(&raw).expect("envelope");
    let cases = raw["data"]["cases"].as_array().expect("cases").len();
    let report = fx
        .replay(|input| {
            let returns: Vec<f64> =
                serde_json::from_value(input["returns"].clone()).expect("returns");
            let confidence = input["confidence"].as_f64().expect("confidence");
            let out = analytics_kit::tail::cornish_fisher_var(&returns, confidence)
                .map_err(|e| format!("{e:?}"))?;
            Ok::<Value, String>(json!({
                "mean": out.mean,
                "sigma": out.sigma,
                "skew": out.skew,
                "excess_kurtosis": out.excess_kurtosis,
                "z": out.z,
                "z_cf": out.z_cf,
                "var": out.var,
                "es": out.es,
            }))
        })
        .expect("replay");
    assert_eq!(report.cases(), cases);
    assert_fully_conformant(&report);
}

#[test]
fn omega_surface_fixture_reports_100_percent() {
    let raw = fixture_json("omega-surface.json");
    let fx = Fixture::from_value(&raw).expect("envelope");
    let cases = raw["data"]["cases"].as_array().expect("cases").len();
    let report = fx
        .replay(|input| {
            let returns: Vec<f64> =
                serde_json::from_value(input["returns"].clone()).expect("returns");
            let thresholds: Vec<f64> =
                serde_json::from_value(input["thresholds"].clone()).expect("thresholds");
            let pairs: Vec<Value> = analytics_kit::omega_surface(&returns, &thresholds)
                .into_iter()
                .map(|(t, v)| json!([t, v]))
                .collect();
            Ok::<Value, std::convert::Infallible>(json!({ "omega": pairs }))
        })
        .expect("replay");
    assert_eq!(report.cases(), cases);
    assert_fully_conformant(&report);
}

#[test]
fn stylebox_loadings_fixture_reports_100_percent() {
    let raw = fixture_json("style-box-loadings.json");
    let fx = Fixture::from_value(&raw).expect("envelope");
    let cases = raw["data"]["cases"].as_array().expect("cases").len();
    let report = fx
        .replay(|input| {
            let loadings = Loadings::from_slice(&[
                input["market"].as_f64().expect("market"),
                input["size"].as_f64().expect("size"),
                input["value"].as_f64().expect("value"),
            ])
            .map_err(|e| format!("{e}"))?;
            let cell = analytics_kit::stylebox::classify(&loadings);
            let score = analytics_kit::stylebox::style_score(&loadings);
            Ok::<Value, String>(json!({
                "size": cell.size.label(),
                "style": cell.style.label(),
                "size_score": score.size,
                "value_score": score.value,
            }))
        })
        .expect("replay");
    assert_eq!(report.cases(), cases);
    // 4 leaves per case: two labels, two scores
    assert_eq!(report.comparisons(), cases * 4);
    assert_fully_conformant(&report);
}

#[test]
fn replay_reports_divergence_with_paths_and_rate() {
    let fx = Fixture::record("broken", Reference::new("hand", "1"))
        .case("case-a", json!({"x": 1}), json!({"y": [1.0, 2.0]}))
        .build();
    let report = fx
        .replay(|_| Ok::<Value, std::convert::Infallible>(json!({"y": [1.0, 3.0]})))
        .expect("replay");
    assert_eq!(report.cases(), 1);
    assert_eq!(report.failed_cases(), 1);
    assert_eq!(report.comparisons(), 2);
    assert_eq!(report.conformed(), 1);
    assert!((report.conformance() - 0.5).abs() < 1e-12);
    assert!(!report.is_fully_conformant());
    assert!(!report.meets(0.9));
    assert!(report.meets(0.5));
    let mismatch = &report.mismatches()[0];
    assert_eq!(mismatch.path, "$.y[1]");
    assert_eq!(mismatch.outcome, Outcome::Outside);
}

#[test]
fn replay_error_is_a_case_level_mismatch() {
    let fx = Fixture::record("errors", Reference::new("hand", "1"))
        .case("bad-sum", json!([5000, 3000, 1000]), json!(0))
        .build();
    let report = fx
        .replay(|input| {
            let weights: Vec<i64> = serde_json::from_value(input.clone()).expect("weights");
            analytics_kit::concentration::hhi(&weights).map(Value::from)
        })
        .expect("replay");
    assert_eq!(report.failed_cases(), 1);
    assert_eq!(report.conformance(), 0.0);
    assert_eq!(report.mismatches()[0].path, "$");
    assert!(report.mismatches()[0]
        .actual
        .as_str()
        .expect("error text")
        .starts_with("<error:"));
}

#[test]
fn empty_replay_is_not_vacuously_conformant() {
    let fx = Fixture::record("empty", Reference::new("hand", "1")).build();
    let report = fx
        .replay(|_| Ok::<Value, std::convert::Infallible>(Value::Null))
        .expect("replay");
    assert_eq!(report.comparisons(), 0);
    assert_eq!(report.conformance(), 0.0);
    assert!(!report.is_fully_conformant());
}

#[test]
fn envelope_is_validated() {
    let ok = r#"{"fmt":"estate.data","ver":1,"kind":"quant.fixture.v1","data":{}}"#;
    let fx = Fixture::from_json_str(ok).expect("valid envelope");
    assert_eq!(fx.ver(), 1);
    assert_eq!(fx.kind(), "quant.fixture.v1");

    assert_eq!(
        Fixture::from_json_str("not json"),
        Err(FixtureError::Malformed)
    );
    assert_eq!(
        Fixture::from_json_str(r#"{"fmt":"other","ver":1,"kind":"quant.fixture.v1","data":{}}"#),
        Err(FixtureError::NotEnvelope)
    );
    assert_eq!(
        Fixture::from_json_str(
            r#"{"fmt":"estate.data","ver":2,"kind":"quant.fixture.v1","data":{}}"#
        ),
        Err(FixtureError::UnsupportedVersion(2))
    );
    assert_eq!(
        Fixture::from_json_str(r#"{"fmt":"estate.data","ver":1,"kind":"other.kind","data":{}}"#),
        Err(FixtureError::WrongKind("other.kind".into()))
    );
    assert_eq!(
        Fixture::from_json_str(r#"{"fmt":"estate.data","ver":1,"kind":"quant.fixture.v1"}"#),
        Err(FixtureError::MissingField("data".into()))
    );
    assert_eq!(
        Fixture::from_json_str(
            r#"{"fmt":"estate.data","ver":1,"kind":"quant.fixture.v1","data":[]}"#
        ),
        Err(FixtureError::WrongType("data".into()))
    );
}

#[test]
fn replay_rejects_unrecorded_payload_and_bad_tolerance() {
    let unrecorded =
        r#"{"fmt":"estate.data","ver":1,"kind":"quant.fixture.v1","data":{"name":"x"}}"#;
    let fx = Fixture::from_json_str(unrecorded).expect("envelope");
    assert_eq!(
        fx.replay(|_| Ok::<Value, std::convert::Infallible>(Value::Null)),
        Err(FixtureError::Malformed)
    );

    let bad_tolerance = r#"{"fmt":"estate.data","ver":1,"kind":"quant.fixture.v1","data":{
        "name":"x","reference":{"implementation":"r","version":"1"},
        "tolerance":{"atol":-1.0,"rtol":0.0},"cases":[]}}"#;
    let fx = Fixture::from_json_str(bad_tolerance).expect("envelope");
    assert_eq!(
        fx.replay(|_| Ok::<Value, std::convert::Infallible>(Value::Null)),
        Err(FixtureError::InvalidTolerance)
    );
}

#[test]
fn recorded_fixture_round_trips_with_provenance() {
    let fx = Fixture::record("round-trip", Reference::new("numpy", "2.1"))
        .tolerance(Tolerance::new(1e-12, 1e-9))
        .updated_at("2026-12-13T00:00:00Z")
        .case("one", json!({"prices": [1.0, 2.0]}), json!({"max": -0.5}))
        .build();
    let text = fx.to_json_string();
    assert_eq!(text, fx.to_json_string(), "serialization is deterministic");
    let back = Fixture::from_json_str(&text).expect("round trip");
    assert_eq!(back, fx);
    assert_eq!(back.updated_at(), Some("2026-12-13T00:00:00Z"));
    assert_eq!(back.data()["reference"]["implementation"], json!("numpy"));
    assert_eq!(back.data()["reference"]["version"], json!("2.1"));
}

fn non_finite_or_finite() -> impl Strategy<Value = f64> {
    prop_oneof![
        Just(f64::NAN),
        Just(f64::INFINITY),
        Just(f64::NEG_INFINITY),
        -1e6..1e6f64,
    ]
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(512))]

    /// The classification is exactly the NS-20 combined bound.
    #[test]
    fn tolerance_classification_matches_ns20(
        expected in -1e12..1e12f64,
        actual in -1e12..1e12f64,
        atol in 0.0..1e6f64,
        rtol in 0.0..1e-3f64,
    ) {
        let tolerance = Tolerance::new(atol, rtol);
        let outcome = tolerance.classify(expected, actual);
        let bound = atol + rtol * expected.abs();
        let error = (actual - expected).abs();
        if expected == actual {
            prop_assert_eq!(outcome, Outcome::Equal);
        } else if error <= bound {
            prop_assert_eq!(outcome, Outcome::Within);
        } else {
            prop_assert_eq!(outcome, Outcome::Outside);
        }
    }

    /// Non-finite values are refused, never compared (NS-23).
    #[test]
    fn non_finite_values_are_refused(
        expected in non_finite_or_finite(),
        actual in non_finite_or_finite(),
    ) {
        prop_assume!(!expected.is_finite() || !actual.is_finite());
        prop_assert_eq!(Tolerance::EXACT.classify(expected, actual), Outcome::NonFinite);
        prop_assert_eq!(Tolerance::new(1.0, 1.0).classify(expected, actual), Outcome::NonFinite);
    }

    /// Only version 1 of the quant.fixture kind is accepted.
    #[test]
    fn envelope_version_and_kind_are_strict(ver in 0u32..4u32, kind_idx in 0usize..3) {
        let kinds = ["quant.fixture.v1", "quant.tape.v1", ""];
        let kind = kinds[kind_idx];
        let text = format!(
            r#"{{"fmt":"estate.data","ver":{ver},"kind":"{kind}","data":{{}}}}"#
        );
        let parsed = Fixture::from_json_str(&text);
        if ver == 1 && kind == "quant.fixture.v1" {
            prop_assert!(parsed.is_ok());
        } else {
            prop_assert!(parsed.is_err());
        }
    }

    /// Recorded fixtures survive serialization with their payload.
    #[test]
    fn recorded_fixtures_round_trip(expected in -1e9..1e9f64, atol in 0.0..1.0f64) {
        let fx = Fixture::record("p", Reference::new("reference", "1"))
            .tolerance(Tolerance::new(atol, 0.0))
            .case("c", json!({"input": 1}), json!({"expected": expected}))
            .build();
        let back = Fixture::from_json_str(&fx.to_json_string()).expect("round trip");
        prop_assert_eq!(back, fx);
    }

    /// The report's rate is its conformed/comparisons ratio and stays in [0, 1].
    #[test]
    fn report_rate_is_consistent(
        expected in prop::collection::vec(-1e6..1e6f64, 0..20),
        actual in prop::collection::vec(-1e6..1e6f64, 0..20),
        atol in 0.0..1.0f64,
    ) {
        let fx = Fixture::record("series", Reference::new("reference", "1"))
            .tolerance(Tolerance::new(atol, 0.0))
            .case("s", json!(expected), json!(actual))
            .build();
        let report = fx
            .replay(|input| Ok::<Value, std::convert::Infallible>(input.clone()))
            .expect("replay");
        let rate = report.conformance();
        prop_assert!((0.0..=1.0).contains(&rate));
        let expected_comparisons = expected.len().max(actual.len());
        prop_assert_eq!(report.comparisons(), expected_comparisons);
        if expected_comparisons > 0 {
            #[allow(clippy::cast_precision_loss)]
            let want = report.conformed() as f64 / report.comparisons() as f64;
            prop_assert!((rate - want).abs() < 1e-12);
        }
    }
}
