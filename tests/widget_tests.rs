//! Widget contract tests (WS-D): registry behavior, deterministic
//! serialization, and the built-in widgets' golden-fixture conformance.
//!
//! The fixtures are embedded with `include_str!` so this test binary
//! also runs under wasmtime (`wasm32-wasip1`) with no preopened
//! filesystem.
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
const TAIL_VAR_FIXTURE: &str = include_str!("fixtures/widget-tail-var.json");
const OMEGA_FIXTURE: &str = include_str!("fixtures/widget-omega.json");
const STYLEBOX_FIXTURE: &str = include_str!("fixtures/widget-stylebox.json");
const STRESS_FIXTURE: &str = include_str!("fixtures/widget-stress.json");
const ATTRIBUTION_FIXTURE: &str = include_str!("fixtures/widget-attribution.json");
const FRONTIER_FIXTURE: &str = include_str!("fixtures/widget-frontier.json");
const OVERLAP_FIXTURE: &str = include_str!("fixtures/widget-overlap.json");
const TANGENCY_FIXTURE: &str = include_str!("fixtures/widget-tangency.json");
const FRONTIER_WEIGHTS_FIXTURE: &str = include_str!("fixtures/widget-frontier-weights.json");
const STRESS_SHOCKS_FIXTURE: &str = include_str!("fixtures/widget-stress-shocks.json");
const MOMENTUM_SIGNAL_FIXTURE: &str = include_str!("fixtures/widget-momentum-signal.json");
const STYLE_CELLS_FIXTURE: &str = include_str!("fixtures/widget-style-cells.json");
const PROBIT_FIXTURE: &str = include_str!("fixtures/widget-probit.json");
const HISTORICAL_VAR_FIXTURE: &str = include_str!("fixtures/widget-historical-var.json");
const ROLLING_HEATMAP_FIXTURE: &str = include_str!("fixtures/widget-rolling-heatmap.json");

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
    assert_eq!(report.cases(), 6);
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
    assert_eq!(report.cases(), 16);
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
    assert_eq!(report.cases(), 6);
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
fn widget_fixtures_are_harness_recorded() {
    // Every checked-in widget fixture is a recorded N-02 payload:
    // rebuilding it through the recorder reproduces the same data block.
    for text in [
        DRAWDOWN_FIXTURE,
        HHI_FIXTURE,
        ROLLING_FIXTURE,
        MOMENTUM_FIXTURE,
        FACTOR_FIXTURE,
        TAIL_VAR_FIXTURE,
        OMEGA_FIXTURE,
        STYLEBOX_FIXTURE,
        STRESS_FIXTURE,
        ATTRIBUTION_FIXTURE,
        FRONTIER_FIXTURE,
        OVERLAP_FIXTURE,
        TANGENCY_FIXTURE,
        FRONTIER_WEIGHTS_FIXTURE,
        STRESS_SHOCKS_FIXTURE,
        MOMENTUM_SIGNAL_FIXTURE,
        STYLE_CELLS_FIXTURE,
        PROBIT_FIXTURE,
        HISTORICAL_VAR_FIXTURE,
        ROLLING_HEATMAP_FIXTURE,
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
            "frontier-weights",
            "hhi",
            "historical-var",
            "momentum",
            "momentum-signal",
            "omega",
            "overlap",
            "probit",
            "rolling-beta",
            "rolling-heatmap",
            "stress",
            "stress-shocks",
            "style-cells",
            "stylebox",
            "tail-var",
            "tangency"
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
fn tail_var_widget_rejects_malformed_input() {
    let registry = builtin_registry();
    for input in [
        json!({}),
        json!({"confidence": 0.95}),
        json!({"returns": [0.01]}),
        json!({"returns": [], "confidence": 0.95}),
        json!({"returns": "nope", "confidence": 0.95}),
        json!({"returns": [0.01, null], "confidence": 0.95}),
        json!({"returns": [0.01], "confidence": "nope"}),
        json!({"returns": [0.01], "confidence": null}),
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

#[test]
fn tail_var_widget_zero_variance_falls_back_to_normal() {
    let registry = builtin_registry();
    let output = registry
        .compute(
            "tail-var",
            &WidgetInput::new(json!({
                "returns": [0.01, 0.01, 0.01, 0.01, 0.01],
                "confidence": 0.95
            })),
        )
        .expect("defined");
    let value = output.as_value();
    let mean = value["mean"].as_f64().expect("mean");
    assert_eq!(value["skew"], json!(0.0));
    assert_eq!(value["excess_kurtosis"], json!(0.0));
    // sigma is zero, so the shape terms drop out: var = es = -mean
    assert_eq!(value["var"].as_f64(), Some(-mean));
    assert_eq!(value["es"].as_f64(), Some(-mean));
}

#[test]
fn tail_var_widget_non_finite_results_are_null() {
    let registry = builtin_registry();
    // Finite inputs whose moments overflow: the derived fields are
    // non-finite, and JSON emits them as null (NS-23), never a finite
    // substitute.
    let output = registry
        .compute(
            "tail-var",
            &WidgetInput::new(json!({
                "returns": [1e308, -1e308, 1e308, -1e308],
                "confidence": 0.95
            })),
        )
        .expect("defined");
    let value = output.as_value();
    assert_eq!(value["sigma"], json!(null));
    assert_eq!(value["var"], json!(null));
    let text = output.to_json_string();
    assert!(!text.contains("NaN"));
    assert!(!text.contains("inf"));
}

#[test]
fn omega_widget_rejects_malformed_input() {
    let registry = builtin_registry();
    for input in [
        json!({}),
        json!({"returns": [0.01]}),
        json!({"thresholds": [0.0]}),
        json!({"returns": "nope", "thresholds": [0.0]}),
        json!({"returns": [0.01], "thresholds": "nope"}),
        json!({"returns": [0.01, null], "thresholds": [0.0]}),
        json!({"returns": [0.01], "thresholds": [null]}),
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
fn omega_widget_zero_denominator_policy() {
    use analytics_kit::omega::OMEGA_SATURATED;

    let registry = builtin_registry();
    let surface = |returns: Value| {
        registry
            .compute(
                "omega",
                &WidgetInput::new(json!({"returns": returns, "thresholds": [0.0]})),
            )
            .expect("defined")
            .into_value()
    };
    // all gains: the loss denominator is zero, saturate finitely
    assert_eq!(
        surface(json!([0.01, 0.02]))["surface"],
        json!([[0.0, OMEGA_SATURATED]])
    );
    // all losses: the gain numerator is zero
    assert_eq!(
        surface(json!([-0.01, -0.02]))["surface"],
        json!([[0.0, 0.0]])
    );
    // every observation exactly at the threshold: 0/0 is neutral
    let output = registry
        .compute(
            "omega",
            &WidgetInput::new(json!({"returns": [0.5, 0.5], "thresholds": [0.5]})),
        )
        .expect("defined");
    assert_eq!(output.as_value()["surface"], json!([[0.5, 1.0]]));
}

#[test]
fn omega_widget_empty_inputs_are_defined() {
    let registry = builtin_registry();
    // empty sample: NaN per threshold, emitted as null (NS-23)
    let output = registry
        .compute(
            "omega",
            &WidgetInput::new(json!({"returns": [], "thresholds": [0.0, 0.1]})),
        )
        .expect("defined");
    assert_eq!(
        output.as_value()["surface"],
        json!([[0.0, null], [0.1, null]])
    );
    // empty thresholds: an empty surface
    let output = registry
        .compute(
            "omega",
            &WidgetInput::new(json!({"returns": [0.01], "thresholds": []})),
        )
        .expect("defined");
    assert_eq!(output.as_value()["surface"], json!([]));
}

#[test]
fn stylebox_widget_rejects_malformed_input() {
    let registry = builtin_registry();
    for input in [
        json!({}),
        json!({"loadings": "nope"}),
        json!({"loadings": {}}),
        json!({"loadings": {"market": 1.0, "size": 0.1}}),
        json!({"loadings": {"market": 1.0, "size": "nope", "value": 0.1}}),
        json!({"loadings": {"market": 1.0, "size": 0.1, "value": null}}),
    ] {
        let err = registry
            .compute("stylebox", &WidgetInput::new(input))
            .expect_err("malformed");
        assert!(
            matches!(err, WidgetError::MalformedInput(_)),
            "unexpected: {err}"
        );
    }
}

#[test]
fn stylebox_widget_threshold_boundaries_are_inclusive_outward() {
    let registry = builtin_registry();
    for (size, value, expected_size, expected_style, cell, name) in [
        (0.25, 0.25, "small", "value", json!([0, 0]), "value-small"),
        (
            -0.25,
            -0.25,
            "large",
            "growth",
            json!([2, 2]),
            "growth-large",
        ),
        (
            0.2499999,
            -0.2499999,
            "mid",
            "blend",
            json!([1, 1]),
            "blend-mid",
        ),
        (0.0, 0.0, "mid", "blend", json!([1, 1]), "blend-mid"),
    ] {
        let output = registry
            .compute(
                "stylebox",
                &WidgetInput::new(json!({
                    "loadings": {"market": 1.0, "size": size, "value": value}
                })),
            )
            .expect("defined");
        let value = output.as_value();
        assert_eq!(value["size"], json!(expected_size));
        assert_eq!(value["style"], json!(expected_style));
        assert_eq!(value["cell"], cell);
        assert_eq!(value["name"], json!(name));
    }
}

#[test]
fn stress_widget_rejects_malformed_input() {
    let registry = builtin_registry();
    for input in [
        json!({}),
        json!({"weights": {"SPY": 0.5}}),
        json!({"scenario": "gfc-2008"}),
        json!({"scenario": "dot-com-2000", "weights": {"SPY": 0.5}}),
        json!({"scenario": "gfc-2008", "weights": [0.5]}),
        json!({"scenario": "gfc-2008", "weights": {"SPY": "nope"}}),
        json!({"scenario": "gfc-2008", "weights": {"SPY": null}}),
        json!({"scenario": "gfc-2008", "weights": {"NOT_AN_ASSET": 0.5}}),
    ] {
        let err = registry
            .compute("stress", &WidgetInput::new(input))
            .expect_err("malformed");
        assert!(
            matches!(err, WidgetError::MalformedInput(_)),
            "unexpected: {err}"
        );
    }
    // JSON cannot carry a non-finite number: an overflowing literal is
    // already rejected at the parse boundary (NS-23).
    assert!(
        WidgetInput::from_json_str(r#"{"scenario":"gfc-2008","weights":{"SPY":1e999}}"#).is_err()
    );
}

#[test]
fn stress_widget_non_finite_result_is_null() {
    let registry = builtin_registry();
    // Finite exposures whose weighted shocks overflow the sum: JSON has
    // no infinity, so the shock is emitted as null (NS-23), never a
    // finite substitute.
    let output = registry
        .compute(
            "stress",
            &WidgetInput::new(json!({
                "scenario": "gfc-2008",
                "weights": {"SPY": 1.7e308, "EFA": 1.7e308}
            })),
        )
        .expect("defined: finite inputs");
    assert_eq!(output.as_value()["portfolio_shock"], json!(null));
    let text = output.to_json_string();
    assert!(!text.contains("inf"));
    assert!(!text.contains("NaN"));
}

#[test]
fn stress_widget_empty_weights_is_the_zero_portfolio() {
    let registry = builtin_registry();
    let output = registry
        .compute(
            "stress",
            &WidgetInput::new(json!({"scenario": "rates-2022", "weights": {}})),
        )
        .expect("defined");
    let value = output.as_value();
    assert_eq!(value["portfolio_shock"], json!(0.0));
    assert_eq!(value["worst_asset"], json!(0));
    assert_eq!(value["drawdown_class"], json!("no-loss"));
    let contributions = value["per_asset_contribution"]
        .as_array()
        .expect("contributions array");
    assert_eq!(contributions.len(), 7);
    assert!(contributions.iter().all(|c| c.as_f64() == Some(0.0)));
}

#[test]
fn attribution_widget_rejects_malformed_input() {
    let registry = builtin_registry();
    for input in [
        json!({}),
        json!({"portfolio_weights": [0.5, 0.5]}),
        json!({
            "portfolio_weights": [0.5, 0.5],
            "benchmark_weights": [0.4, 0.6],
            "portfolio_returns": [0.12, 0.01]
        }),
        json!({
            "portfolio_weights": [0.5],
            "benchmark_weights": [0.4, 0.6],
            "portfolio_returns": [0.12, 0.01],
            "benchmark_returns": [0.10, 0.02]
        }),
        json!({
            "portfolio_weights": [0.5, null],
            "benchmark_weights": [0.4, 0.6],
            "portfolio_returns": [0.12, 0.01],
            "benchmark_returns": [0.10, 0.02]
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
    // JSON cannot carry a non-finite number: an overflowing literal is
    // already rejected at the parse boundary (NS-23).
    assert!(WidgetInput::from_json_str(
        r#"{"portfolio_weights":[1e999],"benchmark_weights":[1.0],"portfolio_returns":[0.1],"benchmark_returns":[0.1]}"#,
    )
    .is_err());
}

#[test]
fn attribution_widget_non_finite_results_are_null() {
    let registry = builtin_registry();
    // Finite inputs whose products overflow: JSON has no NaN or
    // infinity, so the affected fields are emitted as null (NS-23),
    // never a finite substitute.
    let output = registry
        .compute(
            "attribution",
            &WidgetInput::new(json!({
                "portfolio_weights": [1e308, 1e308],
                "benchmark_weights": [1e308, 1e308],
                "portfolio_returns": [1e308, 1e308],
                "benchmark_returns": [1e308, 1e308]
            })),
        )
        .expect("defined: finite inputs");
    assert_eq!(output.as_value()["total_active"], json!(null));
    let text = output.to_json_string();
    assert!(!text.contains("inf"));
    assert!(!text.contains("NaN"));
}

#[test]
fn attribution_widget_empty_slices_are_zero() {
    let registry = builtin_registry();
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
}

#[test]
fn frontier_widget_rejects_malformed_input() {
    let registry = builtin_registry();
    for input in [
        json!({}),
        json!({"mu": [], "cov": [], "n_points": 5}),
        json!({"mu": [0.1, 0.2], "cov": [[0.04, 0.02]], "n_points": 5}),
        json!({"mu": [0.1, 0.2], "cov": [[0.04, 0.02], [0.02, 0.09]]}),
        json!({"mu": [0.1, 0.2], "cov": [[0.04, 0.02], [0.02, 0.09]], "n_points": -1}),
        json!({"mu": [0.1, 0.2], "cov": [[0.04, 0.02], [0.02, 0.09]], "n_points": 2.5}),
        json!({"mu": [0.1, null], "cov": [[0.04, 0.02], [0.02, 0.09]], "n_points": 5}),
        // singular covariance: the solve is refused (L-1)
        json!({"mu": [0.1, 0.2], "cov": [[1.0, 1.0], [1.0, 1.0]], "n_points": 5}),
        // degenerate frontier: constant mu
        json!({"mu": [0.05, 0.05], "cov": [[0.04, 0.0], [0.0, 0.09]], "n_points": 5}),
    ] {
        let err = registry
            .compute("frontier", &WidgetInput::new(input))
            .expect_err("malformed");
        assert!(
            matches!(err, WidgetError::MalformedInput(_)),
            "unexpected: {err}"
        );
    }
    // JSON cannot carry a non-finite number: an overflowing literal is
    // already rejected at the parse boundary (NS-23).
    assert!(WidgetInput::from_json_str(
        r#"{"mu":[1e999,0.2],"cov":[[0.04,0.02],[0.02,0.09]],"n_points":5}"#,
    )
    .is_err());
}

#[test]
fn frontier_widget_n_points_zero_is_empty() {
    let registry = builtin_registry();
    let output = registry
        .compute(
            "frontier",
            &WidgetInput::new(json!({
                "mu": [0.05, 0.08],
                "cov": [[0.02, 0.006], [0.006, 0.05]],
                "n_points": 0
            })),
        )
        .expect("defined");
    assert_eq!(output.as_value()["points"], json!([]));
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

/// Replay one widget fixture through the built-in registry and assert
/// 100% conformance over the expected case count.
fn assert_widget_fixture_replays(name: &str, fixture_text: &str, cases: usize) {
    let fixture = Fixture::from_json_str(fixture_text).expect("widget fixture envelope");
    let registry = builtin_registry();
    let report = fixture
        .replay(|input| {
            registry
                .compute(name, &WidgetInput::new(input.clone()))
                .map(WidgetOutput::into_value)
        })
        .expect("replay");
    assert!(
        report.is_fully_conformant(),
        "{report}: {:#?}",
        report.mismatches()
    );
    assert_eq!(report.conformance_pct(), 100.0, "{report}");
    assert_eq!(report.cases(), cases, "{name}");
    assert!(report.comparisons() > 0);
}

#[test]
fn tangency_widget_replays_golden_fixture_at_100_percent() {
    assert_widget_fixture_replays("tangency", TANGENCY_FIXTURE, 4);
}

#[test]
fn frontier_weights_widget_replays_golden_fixture_at_100_percent() {
    assert_widget_fixture_replays("frontier-weights", FRONTIER_WEIGHTS_FIXTURE, 4);
}

#[test]
fn stress_shocks_widget_replays_golden_fixture_at_100_percent() {
    assert_widget_fixture_replays("stress-shocks", STRESS_SHOCKS_FIXTURE, 5);
}

#[test]
fn momentum_signal_widget_replays_golden_fixture_at_100_percent() {
    assert_widget_fixture_replays("momentum-signal", MOMENTUM_SIGNAL_FIXTURE, 8);
}

#[test]
fn style_cells_widget_replays_golden_fixture_at_100_percent() {
    assert_widget_fixture_replays("style-cells", STYLE_CELLS_FIXTURE, 4);
}

#[test]
fn probit_widget_replays_golden_fixture_at_100_percent() {
    assert_widget_fixture_replays("probit", PROBIT_FIXTURE, 4);
}

#[test]
fn historical_var_widget_replays_golden_fixture_at_100_percent() {
    assert_widget_fixture_replays("historical-var", HISTORICAL_VAR_FIXTURE, 7);
}

#[test]
fn rolling_heatmap_widget_replays_golden_fixture_at_100_percent() {
    assert_widget_fixture_replays("rolling-heatmap", ROLLING_HEATMAP_FIXTURE, 5);
}

#[test]
fn tangency_widget_rejects_malformed_input() {
    let registry = builtin_registry();
    for input in [
        json!({}),
        json!({"mu": [0.1], "cov": [[0.04]]}),
        json!({"mu": [], "cov": [], "rf": 0.0}),
        json!({"mu": [0.1, 0.2], "cov": [[0.04]], "rf": 0.0}),
        json!({"mu": [0.1, 0.2], "cov": [[1.0, 1.0], [1.0, 1.0]], "rf": 0.0}),
        json!({"mu": [0.05, 0.05], "cov": [[0.04, 0.0], [0.0, 0.09]], "rf": 0.05}),
        json!({"mu": [0.1, null], "cov": [[0.04, 0.0], [0.0, 0.09]], "rf": 0.0}),
        json!({"mu": [0.1], "cov": [[0.04]], "rf": "nope"}),
    ] {
        let err = registry
            .compute("tangency", &WidgetInput::new(input))
            .expect_err("malformed");
        assert!(
            matches!(err, WidgetError::MalformedInput(_)),
            "unexpected: {err}"
        );
    }
    // JSON cannot carry a non-finite number: an overflowing literal is
    // already rejected at the parse boundary (NS-23).
    assert!(WidgetInput::from_json_str(r#"{"mu":[1e999],"cov":[[0.04]],"rf":0.0}"#).is_err());
}

#[test]
fn tangency_widget_normalizes_and_reports_negative_sharpe() {
    let registry = builtin_registry();
    // rf above every expected return: the direction sums negative, the
    // normalized portfolio is fully invested, and its Sharpe is negative.
    let output = registry
        .compute(
            "tangency",
            &WidgetInput::new(json!({
                "mu": [0.01, 0.02],
                "cov": [[0.09, 0.01], [0.01, 0.04]],
                "rf": 0.05
            })),
        )
        .expect("defined");
    let value = output.as_value();
    let weights = value["weights"].as_array().expect("weights");
    assert_eq!(weights.len(), 2);
    let total: f64 = weights.iter().map(|w| w.as_f64().expect("weight")).sum();
    assert!((total - 1.0).abs() < 1e-12, "weights sum to one: {total}");
    assert!(
        value["sharpe_annual"].as_f64().expect("sharpe") < 0.0,
        "negative Sharpe for an above-return rf"
    );
}

#[test]
fn frontier_weights_widget_rejects_malformed_input() {
    let registry = builtin_registry();
    for input in [
        json!({}),
        json!({"mu": [0.1], "cov": [[0.04]]}),
        json!({"mu": [0.1], "cov": "nope", "targets": [0.1]}),
        json!({"mu": [], "cov": [], "targets": [0.1]}),
        json!({"mu": [0.1, 0.2], "cov": [[0.04, 0.02]], "targets": [0.1]}),
        json!({"mu": [0.1, 0.2], "cov": [[1.0, 1.0], [1.0, 1.0]], "targets": [0.1]}),
        json!({"mu": [0.1, 0.2], "cov": [[0.04, 0.02], [0.02, 0.09]], "targets": [null]}),
        // single asset: the Merton system is degenerate by construction
        json!({"mu": [0.01], "cov": [[0.04]], "targets": [0.01]}),
    ] {
        let err = registry
            .compute("frontier-weights", &WidgetInput::new(input))
            .expect_err("malformed");
        assert!(
            matches!(err, WidgetError::MalformedInput(_)),
            "unexpected: {err}"
        );
    }
}

#[test]
fn frontier_weights_widget_empty_targets_is_empty() {
    let registry = builtin_registry();
    let output = registry
        .compute(
            "frontier-weights",
            &WidgetInput::new(json!({
                "mu": [0.05, 0.08],
                "cov": [[0.02, 0.006], [0.006, 0.05]],
                "targets": []
            })),
        )
        .expect("defined");
    assert_eq!(output.as_value()["points"], json!([]));
}

#[test]
fn stress_shocks_widget_rejects_malformed_input() {
    let registry = builtin_registry();
    for input in [
        json!({}),
        json!({"weights": [0.5]}),
        json!({"shocks": [-0.1]}),
        json!({"weights": [0.5], "shocks": []}),
        json!({"weights": [0.5, null], "shocks": [-0.1, 0.2]}),
        json!({"weights": [0.5, 0.5], "shocks": [-0.1, "nope"]}),
    ] {
        let err = registry
            .compute("stress-shocks", &WidgetInput::new(input))
            .expect_err("malformed");
        assert!(
            matches!(err, WidgetError::MalformedInput(_)),
            "unexpected: {err}"
        );
    }
}

#[test]
fn stress_shocks_widget_empty_is_the_empty_portfolio() {
    let registry = builtin_registry();
    let output = registry
        .compute(
            "stress-shocks",
            &WidgetInput::new(json!({"weights": [], "shocks": []})),
        )
        .expect("defined");
    let value = output.as_value();
    assert_eq!(value["portfolio_shock"], json!(0.0));
    assert_eq!(value["per_asset_contribution"], json!([]));
    assert_eq!(value["worst_asset"], json!(null));
    assert_eq!(value["drawdown_class"], json!("no-loss"));
}

#[test]
fn momentum_signal_widget_rejects_malformed_input() {
    let registry = builtin_registry();
    for input in [
        json!({}),
        json!({"asset": [1.0], "benchmark": [1.0]}),
        json!({"asset": [1.0], "benchmark": [1.0], "window": -1}),
        json!({"asset": [1.0], "benchmark": [1.0], "window": 2.5}),
        json!({"asset": "nope", "benchmark": [1.0], "window": 2}),
        json!({"asset": [1.0, null], "benchmark": [1.0, 2.0], "window": 1}),
    ] {
        let err = registry
            .compute("momentum-signal", &WidgetInput::new(input))
            .expect_err("malformed");
        assert!(
            matches!(err, WidgetError::MalformedInput(_)),
            "unexpected: {err}"
        );
    }
}

#[test]
fn momentum_signal_widget_window_policy() {
    let registry = builtin_registry();
    for window in [0, 10] {
        let output = registry
            .compute(
                "momentum-signal",
                &WidgetInput::new(json!({
                    "asset": [10.0, 11.0, 12.0],
                    "benchmark": [10.0, 10.5, 11.0],
                    "window": window
                })),
            )
            .expect("defined");
        let value = output.as_value();
        assert_eq!(value["relative_strength"], json!([]), "window {window}");
        assert_eq!(value["signal"], json!(0.0), "window {window}");
    }
}
