//! Widget factory (WS-D): the JSON-in / JSON-out contract between the
//! WS-C math and the widget surface.
//!
//! A widget is a named computation over [`WidgetInput`] (a JSON value)
//! producing a [`WidgetOutput`] (a JSON value). Widgets are resolved by
//! name through [`WidgetRegistry`]; the first real widget,
//! [`DrawdownWidget`], wraps [`crate::drawdown::analyze`].
//!
//! ## Serialization contract
//!
//! Object keys are emitted in sorted order at every depth
//! ([`canonical`]), so the same value always serializes to the same
//! bytes regardless of insertion order. A widget's output is therefore
//! reproducible and fixture-comparable at 100% conformance.
//!
//! ## Adding a widget
//!
//! 1. Implement [`Widget`] for a type with a stable [`Widget::name`].
//! 2. Register it in [`WidgetRegistry::with_builtin`] (or a caller's
//!    registry) and reject nothing silently: a duplicate name is an
//!    error, not a replacement.
//! 3. Record a golden fixture under `tests/fixtures/` through the N-02
//!    harness and replay it in `tests/widget_tests.rs`.

use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

/// Stable name of the drawdown widget.
pub const DRAWDOWN_WIDGET: &str = "drawdown";

/// A widget input: a JSON value, by convention an object.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct WidgetInput(Value);

impl WidgetInput {
    /// Wrap a JSON value.
    #[must_use]
    pub fn new(value: Value) -> Self {
        Self(value)
    }

    /// Parse an input from JSON text.
    ///
    /// # Errors
    /// [`WidgetError::MalformedInput`] when the text is not valid JSON.
    pub fn from_json_str(text: &str) -> Result<Self, WidgetError> {
        serde_json::from_str(text)
            .map(Self)
            .map_err(|err| WidgetError::MalformedInput(format!("invalid JSON: {err}")))
    }

    /// The wrapped value.
    #[must_use]
    pub fn as_value(&self) -> &Value {
        &self.0
    }

    /// Read one field of an object input.
    #[must_use]
    pub fn get(&self, key: &str) -> Option<&Value> {
        self.0.get(key)
    }

    /// Consume the input and return the wrapped value.
    #[must_use]
    pub fn into_value(self) -> Value {
        self.0
    }

    /// Serialize with object keys in sorted order (see [`canonical`]).
    #[must_use]
    pub fn to_json_string(&self) -> String {
        serde_json::to_string(&canonical(&self.0)).unwrap_or_default()
    }
}

/// A widget output: a JSON value produced by [`Widget::compute`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct WidgetOutput(Value);

impl WidgetOutput {
    /// Wrap a JSON value.
    #[must_use]
    pub fn new(value: Value) -> Self {
        Self(value)
    }

    /// Parse an output from JSON text.
    ///
    /// # Errors
    /// [`WidgetError::MalformedInput`] when the text is not valid JSON.
    pub fn from_json_str(text: &str) -> Result<Self, WidgetError> {
        serde_json::from_str(text)
            .map(Self)
            .map_err(|err| WidgetError::MalformedInput(format!("invalid JSON: {err}")))
    }

    /// The wrapped value.
    #[must_use]
    pub fn as_value(&self) -> &Value {
        &self.0
    }

    /// Consume the output and return the wrapped value.
    #[must_use]
    pub fn into_value(self) -> Value {
        self.0
    }

    /// Serialize with object keys in sorted order (see [`canonical`]).
    #[must_use]
    pub fn to_json_string(&self) -> String {
        serde_json::to_string(&canonical(&self.0)).unwrap_or_default()
    }
}

/// Widget contract and registry errors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WidgetError {
    /// A widget with this name is already registered.
    DuplicateName(String),
    /// No widget is registered under this name.
    UnknownWidget(String),
    /// The input does not satisfy the widget's contract.
    MalformedInput(String),
}

impl core::fmt::Display for WidgetError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::DuplicateName(name) => write!(f, "widget already registered: {name}"),
            Self::UnknownWidget(name) => write!(f, "unknown widget: {name}"),
            Self::MalformedInput(msg) => write!(f, "malformed widget input: {msg}"),
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for WidgetError {}

/// The widget contract: a stable name plus a JSON-to-JSON computation.
pub trait Widget {
    /// Stable name used for registry lookup and fixture naming.
    fn name(&self) -> &'static str;

    /// Compute the widget output for `input`.
    ///
    /// # Errors
    /// [`WidgetError::MalformedInput`] when the input does not satisfy
    /// the widget's contract.
    fn compute(&self, input: &WidgetInput) -> Result<WidgetOutput, WidgetError>;
}

/// Name-to-widget registry with deterministic serialization.
///
/// Backed by a `BTreeMap`, so [`WidgetRegistry::names`] and
/// [`WidgetRegistry::to_json_string`] are sorted and reproducible.
#[derive(Default)]
pub struct WidgetRegistry {
    widgets: BTreeMap<&'static str, Box<dyn Widget>>,
}

impl WidgetRegistry {
    /// An empty registry.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// A registry with every built-in widget registered.
    #[must_use]
    pub fn with_builtin() -> Self {
        let mut registry = Self::new();
        // infallible: the built-in names are distinct by construction
        let _ = registry.register(Box::new(DrawdownWidget));
        registry
    }

    /// Register a widget.
    ///
    /// # Errors
    /// [`WidgetError::DuplicateName`] when a widget with the same name
    /// is already registered; the existing widget is kept.
    pub fn register(&mut self, widget: Box<dyn Widget>) -> Result<(), WidgetError> {
        let name = widget.name();
        if self.widgets.contains_key(name) {
            return Err(WidgetError::DuplicateName(name.to_string()));
        }
        self.widgets.insert(name, widget);
        Ok(())
    }

    /// Look a widget up by name.
    ///
    /// # Errors
    /// [`WidgetError::UnknownWidget`] when nothing is registered under
    /// `name`.
    pub fn get(&self, name: &str) -> Result<&dyn Widget, WidgetError> {
        self.widgets
            .get(name)
            .map(Box::as_ref)
            .ok_or_else(|| WidgetError::UnknownWidget(name.to_string()))
    }

    /// Look a widget up and compute it in one step.
    ///
    /// # Errors
    /// [`WidgetError::UnknownWidget`] for an unregistered name, or the
    /// widget's own [`WidgetError::MalformedInput`].
    pub fn compute(&self, name: &str, input: &WidgetInput) -> Result<WidgetOutput, WidgetError> {
        self.get(name)?.compute(input)
    }

    /// Registered names, sorted.
    #[must_use]
    pub fn names(&self) -> Vec<&'static str> {
        self.widgets.keys().copied().collect()
    }

    /// Serialize the registry index deterministically:
    /// `{"widgets":["drawdown", ...]}` with names sorted.
    #[must_use]
    pub fn to_json_string(&self) -> String {
        let value = Value::Object(Map::from_iter([(
            "widgets".to_string(),
            Value::Array(
                self.names()
                    .into_iter()
                    .map(|name| Value::String(name.to_string()))
                    .collect(),
            ),
        )]));
        serde_json::to_string(&canonical(&value)).unwrap_or_default()
    }
}

/// The drawdown widget (W-04 base): wraps [`crate::drawdown::analyze`].
///
/// Input: `{"prices": [number, ...]}`.
/// Output:
/// `{"max_drawdown": number, "trough_index": number,
///   "recovery_index": number | null, "underwater": [number, ...]}`.
#[derive(Debug, Default, Clone, Copy)]
pub struct DrawdownWidget;

impl Widget for DrawdownWidget {
    fn name(&self) -> &'static str {
        DRAWDOWN_WIDGET
    }

    fn compute(&self, input: &WidgetInput) -> Result<WidgetOutput, WidgetError> {
        let prices = input
            .get("prices")
            .ok_or_else(|| WidgetError::MalformedInput("missing `prices`".to_string()))?;
        let prices: Vec<f64> = serde_json::from_value(prices.clone()).map_err(|err| {
            WidgetError::MalformedInput(format!("`prices` must be an array of numbers: {err}"))
        })?;
        let drawdown = crate::drawdown::analyze(&prices);
        let underwater: Vec<f64> = drawdown
            .underwater
            .iter()
            .map(|point| point.fraction)
            .collect();
        let mut output = Map::new();
        output.insert(
            "max_drawdown".to_string(),
            Value::from(drawdown.max_drawdown),
        );
        output.insert(
            "trough_index".to_string(),
            Value::from(drawdown.trough_index as u64),
        );
        output.insert(
            "recovery_index".to_string(),
            drawdown
                .recovery_index
                .map_or(Value::Null, |index| Value::from(index as u64)),
        );
        output.insert(
            "underwater".to_string(),
            Value::Array(underwater.into_iter().map(Value::from).collect()),
        );
        Ok(WidgetOutput::new(Value::Object(output)))
    }
}

/// Canonicalize a JSON value: object keys sorted at every depth.
///
/// `serde_json`'s default map already sorts keys, but the guarantee must
/// survive feature unification (a consumer enabling `preserve_order`
/// must not change this crate's output bytes), so the sort is explicit.
#[must_use]
pub fn canonical(value: &Value) -> Value {
    match value {
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            let mut sorted = Map::new();
            for key in keys {
                sorted.insert(key.clone(), canonical(&map[key]));
            }
            Value::Object(sorted)
        }
        Value::Array(items) => Value::Array(items.iter().map(canonical).collect()),
        other => other.clone(),
    }
}
