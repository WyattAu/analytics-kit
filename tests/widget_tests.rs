//! Widget contract tests (WS-D): registry behavior, deterministic
//! serialization, and the drawdown widget's golden-fixture conformance.
//!
//! The fixture is embedded with `include_str!` so this test binary also
//! runs under wasmtime (`wasm32-wasip1`) with no preopened filesystem.
#![cfg(feature = "json")]

use analytics_kit::fixtures::{Fixture, Reference, Tolerance};
use analytics_kit::widget::{
    canonical, doj_threshold_band, DrawdownWidget, Widget, WidgetError, WidgetInput, WidgetOutput,
    WidgetRegistry, DOJ_HIGHLY_CONCENTRATED, DOJ_MODERATELY_CONCENTRATED, DOJ_UNCONCENTRATED,
};
use serde_json::{json, Value};

const DRAWDOWN_FIXTURE: &str = include_str!("fixtures/widget-drawdown.json");
const HHI_FIXTURE: &str = include_str!("fixtures/widget-hhi.json");
const ROLLING_FIXTURE: &str = include_str!("fixtures/widget-rolling-beta.json");
const MOMENTUM_FIXTURE: &str = include_str!("fixtures/widget-momentum.json");
const FACTOR_FIXTURE: &str = include_str!("fixtures/widget-factor-regression.json");
const OVERLAP_FIXTURE: &str = include_str!("fixtures/widget-overlap.json");
const FRONTIER_FIXTURE: &str = include_str!("fixtures/widget-frontier.json");
const STRESS_FIXTURE: &str = include_str!("fixtures/widget-stress.json");
const ATTRIBUTION_FIXTURE: &str = include_str!("fixtures/widget-attribution.json");
const STYLEBOX_FIXTURE: &str = include_str!("fixtures/widget-stylebox.json");
const OMEGA_FIXTURE: &str = include_str!("fixtures/widget-omega.json");
const TAIL_VAR_FIXTURE: &str = include_str!("fixtures/widget-tail-var.json");

fn drawdown_fixture() -> Fixture {
    Fixture::from_json_str(DRAWDOWN_FIXTURE).expect("widget fixture envelope")
}

fn builtin_registry() -> WidgetRegistry {
    WidgetRegistry::with_builtin()
}

/// A second widget so registry ordering can be exercised without
/// waiting for another built-in.
struct EchoWidget;

impl Widget for EchoWidget {
    fn name(&self) -> &'static str {
        "echo"
    }

    fn compute(&self, input: &WidgetInput) -> Result<WidgetOutput, WidgetError> {
        Ok(WidgetOutput::new(input.as_value().clone()))
    }
}

#[test]
fn drawdown_widget_replays_golden_fixture_at_100_percent() {
    let fixture = drawdown_fixture();
    let registry = builtin_registry();
    let report = fixture
        .replay(|input| {
            registry
                .compute("drawdown", &WidgetInput::new(input.clone()))
                .map(WidgetOutput::into_value)
        })
        .expect("replay");
    assert!(
        report.is_fully_conformant(),
        "{report}: {:#?}",
        report.mismatches()
    );
    assert_eq!(report.conformance_pct(), 100.0, "{report}");
    assert_eq!(report.cases(), 3);
    assert!(report.comparisons() > 0);
}

#[test]
fn hhi_widget_replays_golden_fixture_at_100_percent() {
    let fixture = Fixture::from_json_str(HHI_FIXTURE).expect("hhi fixture envelope");
    let registry = builtin_registry();
    let report = fixture
        .replay(|input| {
            registry
                .compute("hhi", &WidgetInput::new(input.clone()))
                .map(WidgetOutput::into_value)
        })
        .expect("replay");
    assert!(
        report.is_fully_conformant(),
        "{report}: {:#?}",
        report.mismatches()
    );
    assert_eq!(report.conformance_pct(), 100.0, "{report}");
    assert_eq!(report.cases(), 9);
    assert!(report.comparisons() > 0);
}

#[test]
fn rolling_beta_widget_replays_golden_fixture_at_100_percent() {
    let fixture = Fixture::from_json_str(ROLLING_FIXTURE).expect("rolling fixture envelope");
    let registry = builtin_registry();
    let report = fixture
        .replay(|input| {
            registry
                .compute("rolling-beta", &WidgetInput::new(input.clone()))
                .map(WidgetOutput::into_value)
        })
        .expect("replay");
    assert!(
        report.is_fully_conformant(),
        "{report}: {:#?}",
        report.mismatches()
    );
    assert_eq!(report.conformance_pct(), 100.0, "{report}");
    assert_eq!(report.cases(), 6);
    assert!(report.comparisons() > 0);
}

#[test]
fn momentum_widget_replays_golden_fixture_at_100_percent() {
    let fixture = Fixture::from_json_str(MOMENTUM_FIXTURE).expect("momentum fixture envelope");
    let registry = builtin_registry();
    let report = fixture
        .replay(|input| {
            registry
                .compute("momentum", &WidgetInput::new(input.clone()))
                .map(WidgetOutput::into_value)
        })
        .expect("replay");
    assert!(
        report.is_fully_conformant(),
        "{report}: {:#?}",
        report.mismatches()
    );
    assert_eq!(report.conformance_pct(), 100.0, "{report}");
    assert_eq!(report.cases(), 5);
    assert!(report.comparisons() > 0);
}

#[test]
fn factor_regression_widget_replays_golden_fixture_at_100_percent() {
    let fixture = Fixture::from_json_str(FACTOR_FIXTURE).expect("factor fixture envelope");
    let registry = builtin_registry();
    let report = fixture
        .replay(|input| {
            registry
                .compute("factor-regression", &WidgetInput::new(input.clone()))
                .map(WidgetOutput::into_value)
        })
        .expect("replay");
    assert!(
        report.is_fully_conformant(),
        "{report}: {:#?}",
        report.mismatches()
    );
    assert_eq!(report.conformance_pct(), 100.0, "{report}");
    assert_eq!(report.cases(), 2);
    assert!(report.comparisons() > 0);
}

#[test]
fn overlap_widget_replays_golden_fixture_at_100_percent() {
    let fixture = Fixture::from_json_str(OVERLAP_FIXTURE).expect("overlap fixture envelope");
    let registry = builtin_registry();
    let report = fixture
        .replay(|input| {
            registry
                .compute("overlap", &WidgetInput::new(input.clone()))
                .map(WidgetOutput::into_value)
        })
        .expect("replay");
    assert!(
        report.is_fully_conformant(),
        "{report}: {:#?}",
        report.mismatches()
    );
    assert_eq!(report.conformance_pct(), 100.0, "{report}");
    assert_eq!(report.cases(), 5);
    assert!(report.comparisons() > 0);
}

#[test]
fn frontier_widget_replays_golden_fixture_at_100_percent() {
    let fixture = Fixture::from_json_str(FRONTIER_FIXTURE).expect("frontier fixture envelope");
    let registry = builtin_registry();
    let report = fixture
        .replay(|input| {
            registry
                .compute("frontier", &WidgetInput::new(input.clone()))
                .map(WidgetOutput::into_value)
        })
        .expect("replay");
    assert!(
        report.is_fully_conformant(),
        "{report}: {:#?}",
        report.mismatches()
    );
    assert_eq!(report.conformance_pct(), 100.0, "{report}");
    assert_eq!(report.cases(), 5);
    assert!(report.comparisons() > 0);
}

#[test]
fn stress_widget_replays_golden_fixture_at_100_percent() {
    let fixture = Fixture::from_json_str(STRESS_FIXTURE).expect("stress fixture envelope");
    let registry = builtin_registry();
    let report = fixture
        .replay(|input| {
            registry
                .compute("stress", &WidgetInput::new(input.clone()))
                .map(WidgetOutput::into_value)
        })
        .expect("replay");
    assert!(
        report.is_fully_conformant(),
        "{report}: {:#?}",
        report.mismatches()
    );
    assert_eq!(report.conformance_pct(), 100.0, "{report}");
    assert_eq!(report.cases(), 7);
    assert!(report.comparisons() > 0);
}

#[test]
fn attribution_widget_replays_golden_fixture_at_100_percent() {
    let fixture =
        Fixture::from_json_str(ATTRIBUTION_FIXTURE).expect("attribution fixture envelope");
    let registry = builtin_registry();
    let report = fixture
        .replay(|input| {
            registry
                .compute("attribution", &WidgetInput::new(input.clone()))
                .map(WidgetOutput::into_value)
        })
        .expect("replay");
    assert!(
        report.is_fully_conformant(),
        "{report}: {:#?}",
        report.mismatches()
    );
    assert_eq!(report.conformance_pct(), 100.0, "{report}");
    assert_eq!(report.cases(), 4);
    assert!(report.comparisons() > 0);
}

#[test]
fn stylebox_widget_replays_golden_fixture_at_100_percent() {
    let fixture = Fixture::from_json_str(STYLEBOX_FIXTURE).expect("stylebox fixture envelope");
    let registry = builtin_registry();
    let report = fixture
        .replay(|input| {
            registry
                .compute("stylebox", &WidgetInput::new(input.clone()))
                .map(WidgetOutput::into_value)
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
fn omega_widget_replays_golden_fixture_at_100_percent() {
    let fixture = Fixture::from_json_str(OMEGA_FIXTURE).expect("omega fixture envelope");
    let registry = builtin_registry();
    let report = fixture
        .replay(|input| {
            registry
                .compute("omega", &WidgetInput::new(input.clone()))
                .map(WidgetOutput::into_value)
        })
        .expect("replay");
    assert!(
        report.is_fully_conformant(),
        "{report}: {:#?}",
        report.mismatches()
    );
    assert_eq!(report.conformance_pct(), 100.0, "{report}");
    assert_eq!(report.cases(), 6);
    assert!(report.comparisons() > 0);
}

#[test]
fn tail_var_widget_replays_golden_fixture_at_100_percent() {
    let fixture = Fixture::from_json_str(TAIL_VAR_FIXTURE).expect("tail-var fixture envelope");
    let registry = builtin_registry();
    let report = fixture
        .replay(|input| {
            registry
                .compute("tail-var", &WidgetInput::new(input.clone()))
                .map(WidgetOutput::into_value)
        })
        .expect("replay");
    assert!(
        report.is_fully_conformant(),
        "{report}: {:#?}",
        report.mismatches()
    );
    assert_eq!(report.conformance_pct(), 100.0, "{report}");
    assert_eq!(report.cases(), 5);
    assert!(report.comparisons() > 0);
}

#[test]
fn widget_fixtures_are_harness_recorded() {
    // Every checked-in widget fixture is a recorded N-02 payload:
    // rebuilding it through the recorder reproduces the same data block.
    for text in [
        DRAWDOWN_FIXTURE,
        HHI_FIXTURE,
        ROLLING_FIXTURE,
        MOMENTUM_FIXTURE,
        FACTOR_FIXTURE,
        OVERLAP_FIXTURE,
        FRONTIER_FIXTURE,
        STRESS_FIXTURE,
        ATTRIBUTION_FIXTURE,
        STYLEBOX_FIXTURE,
        OMEGA_FIXTURE,
        TAIL_VAR_FIXTURE,
    ] {
        let raw: Value = serde_json::from_str(text).expect("fixture json");
        let data = &raw["data"];
        let mut recorder = Fixture::record(
            data["name"].as_str().expect("name"),
            Reference::new(
                data["reference"]["implementation"]
                    .as_str()
                    .expect("implementation"),
                data["reference"]["version"].as_str().expect("version"),
            ),
        )
        .tolerance(Tolerance::new(
            data["tolerance"]["atol"].as_f64().expect("atol"),
            data["tolerance"]["rtol"].as_f64().expect("rtol"),
        ));
        for case in data["cases"].as_array().expect("cases") {
            recorder = recorder.case(
                case["name"].as_str().expect("case name"),
                case["input"].clone(),
                case["expected"].clone(),
            );
        }
        let rebuilt: Value = serde_json::from_str(&recorder.to_json_string()).expect("recorded");
        assert_eq!(&rebuilt["data"], data);
    }
}

#[test]
fn fixture_roundtrip() {
    let fixture = drawdown_fixture();
    let reparsed = Fixture::from_json_str(&fixture.to_json_string()).expect("roundtrip");
    assert_eq!(fixture.data(), reparsed.data());
    assert_eq!(fixture.kind(), reparsed.kind());
    assert_eq!(fixture.ver(), reparsed.ver());
}

#[test]
fn registry_rejects_duplicate_names() {
    let mut registry = builtin_registry();
    let err = registry
        .register(Box::new(DrawdownWidget))
        .expect_err("duplicate");
    assert_eq!(err, WidgetError::DuplicateName("drawdown".into()));
    // the existing widget is kept, not replaced
    assert_eq!(
        registry.names(),
        vec![
            "attribution",
            "drawdown",
            "factor-regression",
            "frontier",
            "hhi",
            "momentum",
            "omega",
            "overlap",
            "rolling-beta",
            "stress",
            "stylebox",
            "tail-var"
        ]
    );
}

#[test]
fn registry_unknown_widget_errors() {
    let registry = builtin_registry();
    let err = registry.get("nope").err().expect("unknown");
    assert_eq!(err, WidgetError::UnknownWidget("nope".into()));
    let err = registry
        .compute("nope", &WidgetInput::new(json!({"prices": [1, 2]})))
        .expect_err("unknown");
    assert_eq!(err, WidgetError::UnknownWidget("nope".into()));
}

#[test]
fn drawdown_widget_rejects_malformed_input() {
    let registry = builtin_registry();
    for input in [
        json!({}),
        json!({"prices": "nope"}),
        json!({"prices": [1, null]}),
    ] {
        let err = registry
            .compute("drawdown", &WidgetInput::new(input))
            .expect_err("malformed");
        assert!(
            matches!(err, WidgetError::MalformedInput(_)),
            "unexpected: {err}"
        );
    }
    assert!(WidgetInput::from_json_str("{not json").is_err());
}

#[test]
fn widget_output_is_deterministic() {
    let registry = builtin_registry();
    let input = WidgetInput::from_json_str(r#"{"prices":[100,110,120,90,60,70,80,100,115,125]}"#)
        .expect("input");
    let first = registry
        .compute("drawdown", &input)
        .expect("first")
        .to_json_string();
    let second = registry
        .compute("drawdown", &input)
        .expect("second")
        .to_json_string();
    assert_eq!(first, second);
    // and the bytes are canonical: key order is sorted
    let value: Value = serde_json::from_str(&first).expect("output json");
    assert_eq!(
        first,
        serde_json::to_string(&canonical(&value)).expect("canonical")
    );
    let object = value.as_object().expect("object");
    let keys: Vec<&str> = object.keys().map(String::as_str).collect();
    let mut sorted = keys.clone();
    sorted.sort_unstable();
    assert_eq!(keys, sorted);
}

#[test]
fn registry_serialization_is_deterministic() {
    let mut forward = WidgetRegistry::new();
    forward
        .register(Box::new(DrawdownWidget))
        .expect("drawdown");
    forward.register(Box::new(EchoWidget)).expect("echo");

    let mut reverse = WidgetRegistry::new();
    reverse.register(Box::new(EchoWidget)).expect("echo");
    reverse
        .register(Box::new(DrawdownWidget))
        .expect("drawdown");

    assert_eq!(forward.names(), vec!["drawdown", "echo"]);
    assert_eq!(forward.to_json_string(), reverse.to_json_string());
    assert_eq!(
        forward.to_json_string(),
        r#"{"widgets":["drawdown","echo"]}"#
    );
    assert_eq!(forward.to_json_string(), forward.to_json_string());
}

#[test]
fn hhi_widget_rejects_malformed_input() {
    let registry = builtin_registry();
    for input in [
        json!({}),
        json!({"weights": "nope"}),
        json!({"weights": [1, null]}),
        json!({"weights": [1.5, 2.5]}),
        json!({"weights": [-1, 2]}),
        json!({"weights": [1, 2], "sectors": ["a"]}),
        json!({"weights": [1, 2], "sectors": [1, 2]}),
    ] {
        let err = registry
            .compute("hhi", &WidgetInput::new(input))
            .expect_err("malformed");
        assert!(
            matches!(err, WidgetError::MalformedInput(_)),
            "unexpected: {err}"
        );
    }
}

#[test]
fn rolling_beta_widget_rejects_malformed_input() {
    let registry = builtin_registry();
    for input in [
        json!({}),
        json!({"asset": [1.0], "benchmark": [1.0]}),
        json!({"asset": "nope", "benchmark": [1.0], "window": 2}),
        json!({"asset": [1.0], "benchmark": [1.0], "window": -1}),
        json!({"asset": [1.0], "benchmark": [1.0], "window": 2.5}),
        json!({"asset": [1.0, null], "benchmark": [1.0, 2.0], "window": 2}),
    ] {
        let err = registry
            .compute("rolling-beta", &WidgetInput::new(input))
            .expect_err("malformed");
        assert!(
            matches!(err, WidgetError::MalformedInput(_)),
            "unexpected: {err}"
        );
    }
}

#[test]
fn hhi_widget_zero_weights_follow_zero_denominator_convention() {
    let registry = builtin_registry();
    for input in [json!({"weights": []}), json!({"weights": [0, 0, 0]})] {
        let output = registry
            .compute("hhi", &WidgetInput::new(input))
            .expect("a zero total is defined, never NaN");
        let value = output.as_value();
        assert_eq!(value["hhi"], json!(0));
        assert_eq!(value["doj_threshold_band"], json!(DOJ_UNCONCENTRATED));
        assert!(value.get("sector_hhi").is_none());
    }
    // sectors are still reported for a zero total
    let output = registry
        .compute(
            "hhi",
            &WidgetInput::new(json!({"weights": [0, 0], "sectors": ["a", "b"]})),
        )
        .expect("defined");
    assert_eq!(output.as_value()["sector_hhi"], json!(0));
}

#[test]
fn hhi_widget_doj_band_boundaries() {
    assert_eq!(doj_threshold_band(0), DOJ_UNCONCENTRATED);
    assert_eq!(doj_threshold_band(14_999_999), DOJ_UNCONCENTRATED);
    assert_eq!(doj_threshold_band(15_000_000), DOJ_MODERATELY_CONCENTRATED);
    assert_eq!(doj_threshold_band(25_000_000), DOJ_MODERATELY_CONCENTRATED);
    assert_eq!(doj_threshold_band(25_000_001), DOJ_HIGHLY_CONCENTRATED);
}

#[test]
fn rolling_beta_widget_window_policy() {
    let registry = builtin_registry();
    for window in [0, 1, 10] {
        let output = registry
            .compute(
                "rolling-beta",
                &WidgetInput::new(json!({
                    "asset": [0.01, -0.005, 0.02],
                    "benchmark": [0.008, -0.003, 0.015],
                    "window": window
                })),
            )
            .expect("defined");
        for key in ["beta", "tracking_error", "information_ratio"] {
            assert_eq!(output.as_value()[key], json!([]), "window {window}: {key}");
        }
    }
}

#[test]
fn rolling_beta_widget_non_finite_results_are_null() {
    let registry = builtin_registry();
    // Finite inputs whose active returns overflow: the statistics are
    // non-finite, and JSON emits them as null (NS-23), never a finite
    // substitute.
    let output = registry
        .compute(
            "rolling-beta",
            &WidgetInput::new(json!({
                "asset": [1e308, 1e308],
                "benchmark": [-1e308, -1e308],
                "window": 2
            })),
        )
        .expect("defined");
    let value = output.as_value();
    assert_eq!(value["tracking_error"], json!([null]));
    assert_eq!(value["information_ratio"], json!([null]));
    assert!(!output.to_json_string().contains("NaN"));
}

#[test]
fn momentum_widget_rejects_malformed_input() {
    let registry = builtin_registry();
    for input in [
        json!({}),
        json!({"asset": [1.0], "benchmark": [1.0]}),
        json!({"asset": "nope", "benchmark": [1.0], "window": 2}),
        json!({"asset": [1.0], "benchmark": [1.0], "window": -1}),
        json!({"asset": [1.0], "benchmark": [1.0], "window": 2.5}),
        json!({"asset": [1.0, null], "benchmark": [1.0, 2.0], "window": 2}),
        json!({
            "asset": [
                {"name": "a", "prices": [1.0]},
                {"name": "a", "prices": [2.0]}
            ],
            "benchmark": [1.0],
            "window": 1
        }),
    ] {
        let err = registry
            .compute("momentum", &WidgetInput::new(input))
            .expect_err("malformed");
        assert!(
            matches!(err, WidgetError::MalformedInput(_)),
            "unexpected: {err}"
        );
    }
}

#[test]
fn momentum_widget_empty_asset_array_ranks_nothing() {
    let registry = builtin_registry();
    let output = registry
        .compute(
            "momentum",
            &WidgetInput::new(json!({"asset": [], "benchmark": [1.0, 2.0], "window": 1})),
        )
        .expect("defined");
    assert_eq!(output.as_value()["ranking"], json!([]));
}

#[test]
fn factor_regression_widget_rejects_malformed_input() {
    let registry = builtin_registry();
    for input in [
        json!({}),
        json!({"returns": [1.0], "factors": {}}),
        json!({"returns": [1.0], "factors": "nope"}),
        json!({
            "returns": [1.0, 2.0, 3.0, 4.0],
            "factors": {"mkt_rf": [1.0], "smb": [1.0], "hml": [1.0]}
        }),
        json!({
            "returns": [1.0, 2.0, 3.0],
            "factors": {"mkt_rf": [1.0, 2.0, 3.0], "smb": [1.0, 2.0, 3.0], "hml": [1.0, 2.0, 3.0]}
        }),
        json!({
            "returns": [1.0, 2.0, 3.0, 4.0],
            "factors": {"mkt_rf": [1.0, 2.0, 3.0, 4.0], "smb": [1.0, 2.0, 3.0, 4.0], "hml": [1.0, 2.0, 3.0, 4.0]}
        }),
    ] {
        let err = registry
            .compute("factor-regression", &WidgetInput::new(input))
            .expect_err("malformed");
        assert!(
            matches!(err, WidgetError::MalformedInput(_)),
            "unexpected: {err}"
        );
    }
}

#[test]
fn overlap_widget_replays_and_rejects_malformed_input() {
    let registry = builtin_registry();
    for input in [
        json!({}),
        json!({"portfolios": "nope"}),
        json!({"portfolios": [{"name": "a"}]}),
        json!({"portfolios": [{"holdings": "nope"}]}),
        json!({"portfolios": [{"holdings": {"AAPL": null}}]}),
        json!({"portfolios": [{"holdings": {"AAPL": true}}]}),
        json!({"portfolios": [{"holdings": {"AAPL": -0.1}}]}),
        json!({"portfolios": [{"holdings": {}}]}),
    ] {
        let err = registry
            .compute("overlap", &WidgetInput::new(input))
            .expect_err("malformed");
        assert!(
            matches!(err, WidgetError::MalformedInput(_)),
            "unexpected: {err}"
        );
    }
    // an empty portfolios list is defined: two empty matrices
    let output = registry
        .compute("overlap", &WidgetInput::new(json!({"portfolios": []})))
        .expect("defined");
    assert_eq!(output.as_value()["jaccard"], json!([]));
    assert_eq!(output.as_value()["weighted"], json!([]));
    // the diagonal is exactly 1.0 and rows align with the input order
    let output = registry
        .compute(
            "overlap",
            &WidgetInput::new(json!({
                "portfolios": [
                    {"name": "a", "holdings": {"AAPL": 0.6, "MSFT": 0.4}},
                    {"name": "b", "holdings": {"AAPL": 0.3, "TSLA": 0.7}}
                ]
            })),
        )
        .expect("defined");
    let value = output.as_value();
    let weighted = value["weighted"].as_array().expect("rows");
    assert_eq!(weighted.len(), 2);
    assert_eq!(weighted[0][0], json!(1.0));
    assert_eq!(weighted[1][1], json!(1.0));
    assert_eq!(weighted[0][1], value["weighted"][1][0]);
    assert_eq!(value["jaccard"][0][1], json!(1.0 / 3.0));
}

#[test]
fn frontier_widget_edge_policies() {
    let registry = builtin_registry();
    let mu = [0.0004, 0.0008];
    let cov = [[0.0001, 0.00002], [0.00002, 0.0004]];
    // n_points 0 is empty, 1 is exactly the minimum-variance point
    for (n_points, expected) in [(0, 0), (1, 1)] {
        let output = registry
            .compute(
                "frontier",
                &WidgetInput::new(json!({
                    "mu": mu,
                    "cov": cov,
                    "n_points": n_points
                })),
            )
            .expect("defined");
        let points = output.as_value()["points"].as_array().expect("points");
        assert_eq!(points.len(), expected);
    }
    for input in [
        json!({"mu": [], "cov": [], "n_points": 1}),
        json!({"mu": [0.01], "cov": [[0.01, 0.0], [0.0, 0.01]], "n_points": 1}),
        json!({"mu": [0.01], "cov": [[0.01]], "n_points": -1}),
        json!({"mu": [0.01, 0.02], "cov": [[0.01, 0.0], [0.0, 0.01], [0.0, 0.0]], "n_points": 2}),
        json!({"mu": [0.01], "cov": [[0.0]], "n_points": 1}),
    ] {
        let err = registry
            .compute("frontier", &WidgetInput::new(input))
            .expect_err("malformed");
        assert!(
            matches!(err, WidgetError::MalformedInput(_)),
            "unexpected: {err}"
        );
    }
}

#[test]
fn stress_widget_rejects_malformed_input() {
    let registry = builtin_registry();
    for input in [
        json!({}),
        json!({"scenario": "gfc-2008"}),
        json!({"weights": [1.0]}),
        json!({"scenario": 2008, "weights": [1.0]}),
        json!({"scenario": "nope", "weights": [1.0]}),
        json!({"scenario": "gfc-2008", "weights": [1.0]}),
        json!({"scenario": "gfc-2008", "weights": "nope"}),
        json!({"scenario": "gfc-2008", "weights": [1.0, null]}),
    ] {
        let err = registry
            .compute("stress", &WidgetInput::new(input))
            .expect_err("malformed");
        assert!(
            matches!(err, WidgetError::MalformedInput(_)),
            "unexpected: {err}"
        );
    }
}

#[test]
fn stress_widget_worst_asset_and_class() {
    let registry = builtin_registry();
    let output = registry
        .compute(
            "stress",
            &WidgetInput::new(
                json!({"scenario": "gfc-2008", "weights": [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]}),
            ),
        )
        .expect("defined");
    let value = output.as_value();
    assert_eq!(value["worst_asset"], json!(0));
    assert_eq!(value["portfolio_shock"], json!(-0.55));
    assert_eq!(value["drawdown_class"], json!("extreme"));
    // every built-in scenario resolves by name with aligned weights
    for (scenario, weights) in [
        ("gfc-2008", 7),
        ("gfc-2008-factor", 3),
        ("covid-2020", 7),
        ("covid-2020-factor", 3),
        ("rates-2022", 7),
        ("rates-2022-factor", 3),
    ] {
        let ones = vec![1.0; weights];
        let output = registry
            .compute(
                "stress",
                &WidgetInput::new(json!({"scenario": scenario, "weights": ones})),
            )
            .unwrap_or_else(|err| panic!("{scenario}: {err}"));
        assert!(
            output.as_value()["portfolio_shock"].is_number(),
            "{scenario}"
        );
    }
}

#[test]
fn attribution_widget_edge_policies() {
    let registry = builtin_registry();
    // unequal lengths are malformed
    for input in [
        json!({
            "portfolio_weights": [0.5, 0.5],
            "benchmark_weights": [0.5],
            "portfolio_returns": [0.01, 0.02],
            "benchmark_returns": [0.01, 0.02]
        }),
        json!({
            "portfolio_weights": [0.5, 0.5],
            "benchmark_weights": [0.5, 0.5],
            "portfolio_returns": [0.01, 0.02],
            "benchmark_returns": [0.01]
        }),
    ] {
        let err = registry
            .compute("attribution", &WidgetInput::new(input))
            .expect_err("malformed");
        assert!(
            matches!(err, WidgetError::MalformedInput(_)),
            "unexpected: {err}"
        );
    }
    // empty sector arrays are defined and yield zeros (never NaN)
    let output = registry
        .compute(
            "attribution",
            &WidgetInput::new(json!({
                "portfolio_weights": [],
                "benchmark_weights": [],
                "portfolio_returns": [],
                "benchmark_returns": []
            })),
        )
        .expect("defined");
    for key in [
        "allocation",
        "selection",
        "interaction",
        "total_active",
        "portfolio_return",
        "benchmark_return",
    ] {
        assert_eq!(output.as_value()[key], json!(0.0), "{key}");
    }
    // a zero benchmark weight is safe (L-1): selection is simply zero there
    let output = registry
        .compute(
            "attribution",
            &WidgetInput::new(json!({
                "portfolio_weights": [0.1, 0.9],
                "benchmark_weights": [0.0, 1.0],
                "portfolio_returns": [0.03, 0.01],
                "benchmark_returns": [0.02, 0.012]
            })),
        )
        .expect("defined");
    let value = output.as_value();
    assert_eq!(value["portfolio_return"], json!(0.012));
    assert_eq!(value["benchmark_return"], json!(0.012));
    assert_eq!(value["total_active"], json!(0.0));
}

#[test]
fn stylebox_widget_rejects_malformed_input_and_boundaries() {
    let registry = builtin_registry();
    for input in [
        json!({}),
        json!({"market": 1.0, "size": 0.0}),
        json!({"market": 1.0, "size": "small", "value": 0.0}),
        json!({"market": null, "size": 0.0, "value": 0.0}),
    ] {
        let err = registry
            .compute("stylebox", &WidgetInput::new(input))
            .expect_err("malformed");
        assert!(
            matches!(err, WidgetError::MalformedInput(_)),
            "unexpected: {err}"
        );
    }
    // inclusive band boundaries per the documented threshold policy
    let cases = [
        (0.25, 0.25, "small", "value"),
        (-0.25, -0.25, "large", "growth"),
        (0.2499999, -0.2499999, "mid", "blend"),
    ];
    for (size, value, expected_size, expected_style) in cases {
        let output = registry
            .compute(
                "stylebox",
                &WidgetInput::new(json!({"market": 1.0, "size": size, "value": value})),
            )
            .expect("defined");
        let cell = output.as_value();
        assert_eq!(cell["size"], json!(expected_size));
        assert_eq!(cell["style"], json!(expected_style));
        assert_eq!(
            cell["name"],
            json!(format!("{expected_style}-{expected_size}"))
        );
    }
}

#[test]
fn omega_widget_edge_policies() {
    let registry = builtin_registry();
    // empty sample: null omegas (NS-23), finite thresholds
    let output = registry
        .compute(
            "omega",
            &WidgetInput::new(json!({"returns": [], "thresholds": [0.0, 0.01]})),
        )
        .expect("defined");
    assert_eq!(
        output.as_value()["surface"],
        json!([[0.0, null], [0.01, null]])
    );
    // all gains saturate to a finite f64::MAX, never an infinity
    let output = registry
        .compute(
            "omega",
            &WidgetInput::new(json!({"returns": [0.01, 0.02], "thresholds": [0.0]})),
        )
        .expect("defined");
    let surface = output.as_value()["surface"].as_array().expect("surface");
    let omega = surface[0][1].as_f64().expect("finite number");
    assert!(omega.is_finite() && omega > 1e308);
    // every observation at the threshold is exactly 1.0
    let output = registry
        .compute(
            "omega",
            &WidgetInput::new(json!({"returns": [0.5, 0.5], "thresholds": [0.5]})),
        )
        .expect("defined");
    assert_eq!(output.as_value()["surface"], json!([[0.5, 1.0]]));
    // empty threshold grid: an empty surface
    let output = registry
        .compute(
            "omega",
            &WidgetInput::new(json!({"returns": [0.01], "thresholds": []})),
        )
        .expect("defined");
    assert_eq!(output.as_value()["surface"], json!([]));
    for input in [
        json!({"thresholds": [0.0]}),
        json!({"returns": [0.01]}),
        json!({"returns": [0.01], "thresholds": [0.0, null]}),
    ] {
        let err = registry
            .compute("omega", &WidgetInput::new(input))
            .expect_err("malformed");
        assert!(
            matches!(err, WidgetError::MalformedInput(_)),
            "unexpected: {err}"
        );
    }
}

#[test]
fn tail_var_widget_edge_policies() {
    let registry = builtin_registry();
    // an empty series is the source module's typed error
    let err = registry
        .compute(
            "tail-var",
            &WidgetInput::new(json!({"returns": [], "confidence": 0.95})),
        )
        .expect_err("malformed");
    assert!(matches!(err, WidgetError::MalformedInput(_)), "{err}");
    // a constant series carries zero shape and var = es = -mean
    let constant: Vec<f64> = vec![0.01; 20];
    let output = registry
        .compute(
            "tail-var",
            &WidgetInput::new(json!({"returns": constant, "confidence": 0.95})),
        )
        .expect("defined");
    let value = output.as_value();
    assert_eq!(value["mean"], json!(0.01));
    assert_eq!(value["sigma"], json!(0.0));
    assert_eq!(value["skew"], json!(0.0));
    assert_eq!(value["excess_kurtosis"], json!(0.0));
    assert_eq!(value["var"], json!(-0.01));
    assert_eq!(value["es"], json!(-0.01));
    // confidence outside (0, 1) is not clamped (NS-11): the non-finite
    // quantiles and risk numbers are null (NS-23), the moments stay finite
    for confidence in [0.0, 1.0] {
        let output = registry
            .compute(
                "tail-var",
                &WidgetInput::new(
                    json!({"returns": [0.01, -0.02, 0.03, 0.005], "confidence": confidence}),
                ),
            )
            .expect("defined");
        let value = output.as_value();
        assert_eq!(value["z"], json!(null), "confidence {confidence}");
        assert_eq!(value["z_cf"], json!(null), "confidence {confidence}");
        assert_eq!(value["var"], json!(null), "confidence {confidence}");
        assert_eq!(value["es"], json!(null), "confidence {confidence}");
        assert!(value["mean"].is_number());
        assert!(value["sigma"].is_number());
        assert!(!output.to_json_string().contains("NaN"));
    }
    for input in [
        json!({"confidence": 0.95}),
        json!({"returns": [0.01], "confidence": "high"}),
        json!({"returns": [0.01, null], "confidence": 0.95}),
    ] {
        let err = registry
            .compute("tail-var", &WidgetInput::new(input))
            .expect_err("malformed");
        assert!(
            matches!(err, WidgetError::MalformedInput(_)),
            "unexpected: {err}"
        );
    }
}
