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
const TAIL_VAR_FIXTURE: &str = include_str!("fixtures/widget-tail-var.json");
const OMEGA_FIXTURE: &str = include_str!("fixtures/widget-omega.json");
const STYLEBOX_FIXTURE: &str = include_str!("fixtures/widget-stylebox.json");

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
            "drawdown",
            "factor-regression",
            "hhi",
            "momentum",
            "omega",
            "rolling-beta",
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
