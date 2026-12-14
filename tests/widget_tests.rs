//! Widget contract tests (WS-D): registry behavior, deterministic
//! serialization, and the drawdown widget's golden-fixture conformance.
//!
//! The fixture is embedded with `include_str!` so this test binary also
//! runs under wasmtime (`wasm32-wasip1`) with no preopened filesystem.
#![cfg(feature = "json")]

use analytics_kit::fixtures::{Fixture, Reference, Tolerance};
use analytics_kit::widget::{
    canonical, DrawdownWidget, Widget, WidgetError, WidgetInput, WidgetOutput, WidgetRegistry,
};
use serde_json::{json, Value};

const DRAWDOWN_FIXTURE: &str = include_str!("fixtures/widget-drawdown.json");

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
fn drawdown_widget_fixture_is_harness_recorded() {
    // The checked-in fixture is a recorded N-02 payload: rebuilding it
    // through the recorder reproduces the same data block.
    let raw: Value = serde_json::from_str(DRAWDOWN_FIXTURE).expect("fixture json");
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
    assert_eq!(registry.names(), vec!["drawdown"]);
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
