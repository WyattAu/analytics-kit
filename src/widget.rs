//! Widget factory (WS-D): the JSON-in / JSON-out contract between the
//! WS-C math and the widget surface.
//!
//! A widget is a named computation over [`WidgetInput`] (a JSON value)
//! producing a [`WidgetOutput`] (a JSON value). Widgets are resolved by
//! name through [`WidgetRegistry`]. The built-ins are [`DrawdownWidget`]
//! (wraps [`crate::drawdown::analyze`]), [`HhiWidget`] (wraps
//! [`crate::concentration::hhi`] with the DOJ threshold overlay),
//! [`RollingBetaWidget`] (wraps [`crate::rolling`]), [`MomentumWidget`]
//! (wraps [`crate::momentum::rotation_rank`]), [`FactorRegressionWidget`]
//! (wraps [`crate::factor_regression::regress`]), [`TailVarWidget`]
//! (wraps [`crate::tail::cornish_fisher_var`]), [`OmegaWidget`] (wraps
//! [`crate::omega::omega_surface`]), [`StyleBoxWidget`] (wraps
//! [`crate::stylebox::classify`]), [`StressWidget`] (wraps
//! [`crate::stress::replay`]), [`AttributionWidget`] (wraps
//! [`crate::attribution::brinson`]), [`FrontierWidget`] (wraps
//! [`crate::frontier::frontier_points`]), [`OverlapWidget`] (wraps
//! [`crate::overlap`]), [`TangencyWidget`] (wraps
//! [`crate::frontier::tangency_portfolio`]), [`FrontierWeightsWidget`]
//! (wraps [`crate::frontier::frontier`]), [`StressShocksWidget`] (wraps
//! [`crate::stress::replay_shocks`]), [`MomentumSignalWidget`]
//! (wraps [`crate::momentum::relative_strength`] with
//! [`crate::momentum::momentum_signal`]), [`StyleCellsWidget`] (wraps
//! [`crate::stylebox::style_cells`]), [`ProbitWidget`] (wraps
//! [`crate::tail::probit`]), [`HistoricalVarWidget`] (wraps
//! [`crate::tail::historical_var`]), and [`RollingHeatmapWidget`] (wraps
//! [`crate::rolling::rolling_beta_heatmap`]).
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

/// Stable name of the HHI concentration widget.
pub const HHI_WIDGET: &str = "hhi";

/// Stable name of the rolling-beta widget.
pub const ROLLING_BETA_WIDGET: &str = "rolling-beta";

/// Stable name of the momentum rotation widget.
pub const MOMENTUM_WIDGET: &str = "momentum";

/// Stable name of the Fama-French factor-regression widget.
pub const FACTOR_REGRESSION_WIDGET: &str = "factor-regression";

/// Stable name of the Cornish-Fisher tail-VaR widget.
pub const TAIL_VAR_WIDGET: &str = "tail-var";

/// Stable name of the omega-ratio surface widget.
pub const OMEGA_WIDGET: &str = "omega";

/// Stable name of the style-box widget.
pub const STYLEBOX_WIDGET: &str = "stylebox";

/// Stable name of the historical stress-replay widget.
pub const STRESS_WIDGET: &str = "stress";

/// Stable name of the Brinson attribution widget.
pub const ATTRIBUTION_WIDGET: &str = "attribution";

/// Stable name of the efficient-frontier widget.
pub const FRONTIER_WIDGET: &str = "frontier";

/// Stable name of the tangency (maximum-Sharpe) widget.
pub const TANGENCY_WIDGET: &str = "tangency";

/// Stable name of the frontier-weights widget.
pub const FRONTIER_WEIGHTS_WIDGET: &str = "frontier-weights";

/// Stable name of the raw-shock stress-replay widget.
pub const STRESS_SHOCKS_WIDGET: &str = "stress-shocks";

/// Stable name of the momentum-signal widget.
pub const MOMENTUM_SIGNAL_WIDGET: &str = "momentum-signal";

/// Stable name of the relative style-cells widget.
pub const STYLE_CELLS_WIDGET: &str = "style-cells";

/// Stable name of the inverse-normal (probit) widget.
pub const PROBIT_WIDGET: &str = "probit";

/// Stable name of the historical-VaR widget.
pub const HISTORICAL_VAR_WIDGET: &str = "historical-var";

/// Stable name of the per-asset rolling-beta heatmap widget.
pub const ROLLING_HEATMAP_WIDGET: &str = "rolling-heatmap";

/// DOJ band: HHI below 1500 (on the 0-10,000 scale).
pub const DOJ_UNCONCENTRATED: &str = "unconcentrated";

/// DOJ band: HHI from 1500 to 2500 inclusive.
pub const DOJ_MODERATELY_CONCENTRATED: &str = "moderately_concentrated";

/// DOJ band: HHI above 2500.
pub const DOJ_HIGHLY_CONCENTRATED: &str = "highly_concentrated";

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
        let _ = registry.register(Box::new(HhiWidget));
        let _ = registry.register(Box::new(RollingBetaWidget));
        let _ = registry.register(Box::new(MomentumWidget));
        let _ = registry.register(Box::new(FactorRegressionWidget));
        let _ = registry.register(Box::new(TailVarWidget));
        let _ = registry.register(Box::new(OmegaWidget));
        let _ = registry.register(Box::new(StyleBoxWidget));
        let _ = registry.register(Box::new(StressWidget));
        let _ = registry.register(Box::new(AttributionWidget));
        let _ = registry.register(Box::new(FrontierWidget));
        let _ = registry.register(Box::new(OverlapWidget));
        let _ = registry.register(Box::new(TangencyWidget));
        let _ = registry.register(Box::new(FrontierWeightsWidget));
        let _ = registry.register(Box::new(StressShocksWidget));
        let _ = registry.register(Box::new(MomentumSignalWidget));
        let _ = registry.register(Box::new(StyleCellsWidget));
        let _ = registry.register(Box::new(ProbitWidget));
        let _ = registry.register(Box::new(HistoricalVarWidget));
        let _ = registry.register(Box::new(RollingHeatmapWidget));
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

/// Classify a holdings HHI (basis-point-squared) into the DOJ band.
///
/// The DOJ thresholds are stated on the standard 0-10,000 scale, so the
/// basis-point-squared HHI is compared against their scaled forms:
/// above 2500 (25,000,000) is highly concentrated, 1500-2500
/// (15,000,000-25,000,000) moderately concentrated, below 1500
/// unconcentrated.
#[must_use]
pub fn doj_threshold_band(hhi: i64) -> &'static str {
    if hhi > 25_000_000 {
        DOJ_HIGHLY_CONCENTRATED
    } else if hhi >= 15_000_000 {
        DOJ_MODERATELY_CONCENTRATED
    } else {
        DOJ_UNCONCENTRATED
    }
}

/// Normalise relative weights to exactly 10,000 basis points.
///
/// Integer division allocates the floor share and the drift is added to
/// the first weight, so the result is deterministic and sums to exactly
/// 10,000. `None` is returned for a zero total (empty or all-zero
/// weights): the call site applies the L-1 zero-denominator convention.
fn normalize_bp(weights: &[i64]) -> Result<Option<Vec<i64>>, WidgetError> {
    let mut total: i64 = 0;
    for &w in weights {
        if w < 0 {
            return Err(WidgetError::MalformedInput(
                "`weights` must be non-negative".to_string(),
            ));
        }
        total = total
            .checked_add(w)
            .ok_or_else(|| WidgetError::MalformedInput("`weights` sum overflows".to_string()))?;
    }
    if total == 0 {
        return Ok(None);
    }
    let mut bp: Vec<i64> = weights
        .iter()
        .map(|&w| (i128::from(w) * 10_000 / i128::from(total)) as i64)
        .collect();
    let drift = 10_000 - bp.iter().sum::<i64>();
    bp[0] += drift; // total > 0, so the slice is non-empty
    Ok(Some(bp))
}

/// Parse a required array field of numbers into `f64`.
fn f64_array(input: &WidgetInput, field: &str) -> Result<Vec<f64>, WidgetError> {
    let value = input
        .get(field)
        .ok_or_else(|| WidgetError::MalformedInput(format!("missing `{field}`")))?;
    serde_json::from_value(value.clone()).map_err(|err| {
        WidgetError::MalformedInput(format!("`{field}` must be an array of numbers: {err}"))
    })
}

/// Parse a required array field of integers into `i64`.
fn i64_array(input: &WidgetInput, field: &str) -> Result<Vec<i64>, WidgetError> {
    let value = input
        .get(field)
        .ok_or_else(|| WidgetError::MalformedInput(format!("missing `{field}`")))?;
    serde_json::from_value(value.clone()).map_err(|err| {
        WidgetError::MalformedInput(format!("`{field}` must be an array of integers: {err}"))
    })
}

/// Parse a required non-negative integer field into `usize`.
fn usize_field(input: &WidgetInput, field: &str) -> Result<usize, WidgetError> {
    let value = input
        .get(field)
        .and_then(Value::as_u64)
        .ok_or_else(|| WidgetError::MalformedInput(format!("missing or non-integer `{field}`")))?;
    usize::try_from(value)
        .map_err(|_| WidgetError::MalformedInput(format!("`{field}` exceeds the platform size")))
}

/// A `f64` as a JSON number, or `null` when non-finite.
///
/// JSON has no NaN or infinity; a non-finite result is emitted as
/// `null` rather than silently replaced by a finite value (NS-23).
fn json_number(x: f64) -> Value {
    if x.is_finite() {
        Value::from(x)
    } else {
        Value::Null
    }
}

/// The HHI concentration widget (W-05 base): wraps
/// [`crate::concentration::hhi`] with the DOJ threshold overlay.
///
/// Input: `{"weights": [integer, ...]}` with optional
/// `"sectors": [label, ...]` parallel to the weights. Weights are
/// relative and normalised to exactly 10,000 basis points before the
/// HHI is computed; negative weights are rejected.
///
/// Output: `{"hhi": integer, "doj_threshold_band": string}` plus
/// `"sector_hhi": integer` when sectors are given. `sector_hhi` is the
/// HHI across sector-aggregated weights (the same function applied to
/// the per-sector totals).
///
/// Edge policy: empty or all-zero weights have a zero total, so the
/// zero denominator follows L-1: `hhi` (and `sector_hhi`) are `0` and
/// the band is [`DOJ_UNCONCENTRATED`], never NaN.
#[derive(Debug, Default, Clone, Copy)]
pub struct HhiWidget;

impl Widget for HhiWidget {
    fn name(&self) -> &'static str {
        HHI_WIDGET
    }

    fn compute(&self, input: &WidgetInput) -> Result<WidgetOutput, WidgetError> {
        let weights = i64_array(input, "weights")?;
        let sectors: Option<Vec<String>> = match input.get("sectors") {
            Some(value) => Some(serde_json::from_value(value.clone()).map_err(|err| {
                WidgetError::MalformedInput(format!("`sectors` must be an array of strings: {err}"))
            })?),
            None => None,
        };
        if let Some(sectors) = &sectors {
            if sectors.len() != weights.len() {
                return Err(WidgetError::MalformedInput(format!(
                    "`sectors` has {} labels for {} weights",
                    sectors.len(),
                    weights.len()
                )));
            }
        }
        let bp = normalize_bp(&weights)?;
        let (hhi, sector_hhi) = match bp {
            None => (0, sectors.as_ref().map(|_| 0)),
            Some(bp) => {
                let hhi = crate::concentration::hhi(&bp).map_err(|err| {
                    WidgetError::MalformedInput(format!("invalid normalized weights: {err}"))
                })?;
                let sector_hhi = match &sectors {
                    None => None,
                    Some(sectors) => {
                        let mut totals: BTreeMap<&str, i64> = BTreeMap::new();
                        for (label, &w) in sectors.iter().zip(&bp) {
                            *totals.entry(label.as_str()).or_insert(0) += w;
                        }
                        let aggregated: Vec<i64> = totals.values().copied().collect();
                        Some(crate::concentration::hhi(&aggregated).map_err(|err| {
                            WidgetError::MalformedInput(format!("invalid sector totals: {err}"))
                        })?)
                    }
                };
                (hhi, sector_hhi)
            }
        };
        let mut output = Map::new();
        output.insert("hhi".to_string(), Value::from(hhi));
        if let Some(sector_hhi) = sector_hhi {
            output.insert("sector_hhi".to_string(), Value::from(sector_hhi));
        }
        output.insert(
            "doj_threshold_band".to_string(),
            Value::from(doj_threshold_band(hhi)),
        );
        Ok(WidgetOutput::new(Value::Object(output)))
    }
}

/// The rolling-beta widget (W-13/W-14/W-19 base): wraps
/// [`crate::rolling`].
///
/// Input: `{"asset": [number, ...], "benchmark": [number, ...],
/// "window": integer}`.
/// Output: `{"beta": [...], "tracking_error": [...],
/// "information_ratio": [...]}`, one estimate per full window.
///
/// Edge policy follows the rolling module: `window` 0, 1, or longer
/// than the common series length yields empty arrays; unequal series
/// lengths use the common prefix; a zero denominator yields `0.0`.
/// JSON cannot carry NaN or infinity, and a non-finite result is
/// emitted as `null` (NS-23), never a finite substitute.
#[derive(Debug, Default, Clone, Copy)]
pub struct RollingBetaWidget;

impl Widget for RollingBetaWidget {
    fn name(&self) -> &'static str {
        ROLLING_BETA_WIDGET
    }

    fn compute(&self, input: &WidgetInput) -> Result<WidgetOutput, WidgetError> {
        let asset = f64_array(input, "asset")?;
        let benchmark = f64_array(input, "benchmark")?;
        let window = input.get("window").and_then(Value::as_u64).ok_or_else(|| {
            WidgetError::MalformedInput("missing or non-integer `window`".to_string())
        })?;
        let window = usize::try_from(window).map_err(|_| {
            WidgetError::MalformedInput("`window` exceeds the platform size".to_string())
        })?;
        let beta = crate::rolling::rolling_beta(&asset, &benchmark, window);
        let tracking_error = crate::rolling::rolling_tracking_error(&asset, &benchmark, window);
        let information_ratio =
            crate::rolling::rolling_information_ratio(&asset, &benchmark, window);
        let mut output = Map::new();
        output.insert(
            "beta".to_string(),
            Value::Array(beta.into_iter().map(json_number).collect()),
        );
        output.insert(
            "tracking_error".to_string(),
            Value::Array(tracking_error.into_iter().map(json_number).collect()),
        );
        output.insert(
            "information_ratio".to_string(),
            Value::Array(information_ratio.into_iter().map(json_number).collect()),
        );
        Ok(WidgetOutput::new(Value::Object(output)))
    }
}

/// One named asset series for the momentum widget.
#[derive(Debug, Deserialize)]
struct NamedAsset {
    name: String,
    prices: Vec<f64>,
}

/// The momentum rotation widget (W-16 base): wraps
/// [`crate::momentum::rotation_rank`].
///
/// Input: `{"asset": [...], "benchmark": [number, ...],
/// "window": integer}`. `asset` is either one flat price array (ranked
/// as the single asset `"asset"`) or an array of
/// `{"name": string, "prices": [number, ...]}` objects; names must be
/// distinct.
///
/// Output: `{"ranking": [[name, score], ...]}` ordered by score
/// descending, ties by name ascending (see
/// [`crate::momentum::rotation_rank`]).
///
/// Edge policy follows the momentum module: no full lookback scores
/// `0.0`, a zero benchmark denominator is `0.0` (L-1), and a non-finite
/// score is emitted as `null` (NS-23), never a finite substitute.
#[derive(Debug, Default, Clone, Copy)]
pub struct MomentumWidget;

impl Widget for MomentumWidget {
    fn name(&self) -> &'static str {
        MOMENTUM_WIDGET
    }

    fn compute(&self, input: &WidgetInput) -> Result<WidgetOutput, WidgetError> {
        let benchmark = f64_array(input, "benchmark")?;
        let window = usize_field(input, "window")?;
        let asset = input
            .get("asset")
            .ok_or_else(|| WidgetError::MalformedInput("missing `asset`".to_string()))?;
        let items = asset
            .as_array()
            .ok_or_else(|| WidgetError::MalformedInput("`asset` must be an array".to_string()))?;
        let assets: Vec<(String, Vec<f64>)> = if !items.is_empty()
            && items.iter().all(Value::is_number)
        {
            let prices: Vec<f64> = serde_json::from_value(asset.clone()).map_err(|err| {
                WidgetError::MalformedInput(format!("`asset` must be an array of numbers: {err}"))
            })?;
            vec![("asset".to_string(), prices)]
        } else {
            let mut named: Vec<(String, Vec<f64>)> = Vec::with_capacity(items.len());
            for item in items {
                let parsed: NamedAsset = serde_json::from_value(item.clone()).map_err(|err| {
                    WidgetError::MalformedInput(format!(
                        "`asset` entries must be {{name, prices}}: {err}"
                    ))
                })?;
                if named.iter().any(|(name, _)| name == &parsed.name) {
                    return Err(WidgetError::MalformedInput(format!(
                        "duplicate asset name: {}",
                        parsed.name
                    )));
                }
                named.push((parsed.name, parsed.prices));
            }
            named
        };
        let refs: Vec<(&str, &[f64])> = assets
            .iter()
            .map(|(name, prices)| (name.as_str(), prices.as_slice()))
            .collect();
        let ranking = crate::momentum::rotation_rank(&refs, &benchmark, window);
        let rows: Vec<Value> = ranking
            .into_iter()
            .map(|(name, score)| Value::Array(vec![Value::from(name), json_number(score)]))
            .collect();
        let mut output = Map::new();
        output.insert("ranking".to_string(), Value::Array(rows));
        Ok(WidgetOutput::new(Value::Object(output)))
    }
}

/// The Fama-French factor-regression widget (A-03 surface): wraps
/// [`crate::factor_regression::regress`].
///
/// Input: `{"returns": [number, ...],
/// "factors": {"mkt_rf": [...], "smb": [...], "hml": [...]}}`, all
/// four series the same length. `returns` is the dependent series
/// (excess return); the factors are aligned by index.
///
/// Output: `{"alpha": number, "beta_mkt": number, "beta_smb": number,
/// "beta_hml": number, "r2": number, "n": integer}`.
///
/// Malformed input covers mismatched lengths, fewer than four rows, and
/// collinear factors (the typed regression error is surfaced in the
/// message). Non-finite coefficients are emitted as `null` (NS-23).
#[derive(Debug, Default, Clone, Copy)]
pub struct FactorRegressionWidget;

impl Widget for FactorRegressionWidget {
    fn name(&self) -> &'static str {
        FACTOR_REGRESSION_WIDGET
    }

    fn compute(&self, input: &WidgetInput) -> Result<WidgetOutput, WidgetError> {
        let returns = f64_array(input, "returns")?;
        let factors = input
            .get("factors")
            .and_then(Value::as_object)
            .ok_or_else(|| WidgetError::MalformedInput("missing `factors` object".to_string()))?;
        let factor = |name: &str| -> Result<Vec<f64>, WidgetError> {
            let value = factors
                .get(name)
                .ok_or_else(|| WidgetError::MalformedInput(format!("missing `factors.{name}`")))?;
            serde_json::from_value(value.clone()).map_err(|err| {
                WidgetError::MalformedInput(format!(
                    "`factors.{name}` must be an array of numbers: {err}"
                ))
            })
        };
        let mkt_rf = factor("mkt_rf")?;
        let smb = factor("smb")?;
        let hml = factor("hml")?;
        let n = returns.len();
        for (name, series) in [("mkt_rf", &mkt_rf), ("smb", &smb), ("hml", &hml)] {
            if series.len() != n {
                return Err(WidgetError::MalformedInput(format!(
                    "`factors.{name}` has {} values for {n} returns",
                    series.len()
                )));
            }
        }
        let rows: Vec<crate::factor_regression::RegressionRow> = (0..n)
            .map(|i| crate::factor_regression::RegressionRow {
                date: i as i64,
                y: returns[i],
                mkt: mkt_rf[i],
                smb: smb[i],
                hml: hml[i],
            })
            .collect();
        let ols = crate::factor_regression::regress(&rows).map_err(|err| {
            WidgetError::MalformedInput(format!("factor regression failed: {err:?}"))
        })?;
        let mut output = Map::new();
        output.insert("alpha".to_string(), json_number(ols.beta[0]));
        output.insert("beta_mkt".to_string(), json_number(ols.beta[1]));
        output.insert("beta_smb".to_string(), json_number(ols.beta[2]));
        output.insert("beta_hml".to_string(), json_number(ols.beta[3]));
        output.insert("r2".to_string(), json_number(ols.r2));
        output.insert("n".to_string(), Value::from(ols.n as u64));
        Ok(WidgetOutput::new(Value::Object(output)))
    }
}

/// The Cornish-Fisher tail-VaR widget (A-05 surface): wraps
/// [`crate::tail::cornish_fisher_var`].
///
/// Input: `{"returns": [number, ...], "confidence": number}`.
/// Output: `{"mean", "sigma", "skew", "excess_kurtosis", "z", "z_cf",
/// "var", "es"}`, all numbers.
///
/// Edge policy follows the tail module: an empty series is malformed
/// input (the module's `VarError::Empty`); fewer than four observations
/// or zero variance fall back to the normal quantile with `S = K = 0`
/// (a constant series gives `var = es = -mean`, never a NaN ratio);
/// `confidence` is not clamped (NS-11), so a value outside `(0, 1)`
/// yields non-finite fields. A non-finite observation or an overflowing
/// moment propagates, and JSON emits the non-finite field as `null`
/// (NS-23), never a finite substitute.
#[derive(Debug, Default, Clone, Copy)]
pub struct TailVarWidget;

impl Widget for TailVarWidget {
    fn name(&self) -> &'static str {
        TAIL_VAR_WIDGET
    }

    fn compute(&self, input: &WidgetInput) -> Result<WidgetOutput, WidgetError> {
        let returns = f64_array(input, "returns")?;
        let confidence = input
            .get("confidence")
            .and_then(Value::as_f64)
            .ok_or_else(|| {
                WidgetError::MalformedInput("missing or non-numeric `confidence`".to_string())
            })?;
        let result = crate::tail::cornish_fisher_var(&returns, confidence)
            .map_err(|err| WidgetError::MalformedInput(format!("tail VaR failed: {err:?}")))?;
        let mut output = Map::new();
        for (key, value) in [
            ("mean", result.mean),
            ("sigma", result.sigma),
            ("skew", result.skew),
            ("excess_kurtosis", result.excess_kurtosis),
            ("z", result.z),
            ("z_cf", result.z_cf),
            ("var", result.var),
            ("es", result.es),
        ] {
            output.insert(key.to_string(), json_number(value));
        }
        Ok(WidgetOutput::new(Value::Object(output)))
    }
}

/// The omega-ratio surface widget (A-06 surface): wraps
/// [`crate::omega::omega_surface`].
///
/// Input: `{"returns": [number, ...], "thresholds": [number, ...]}`.
/// Output: `{"surface": [[threshold, omega], ...]}`, one pair per
/// threshold in input order.
///
/// Edge policy follows the omega module: an empty sample yields `null`
/// per threshold (NaN, NS-23); a zero loss denominator saturates at
/// [`crate::omega::OMEGA_SATURATED`] (a finite `f64::MAX`, never
/// infinity); an all-loss sample is `0.0`; a sample sitting exactly on
/// the threshold is `1.0`. An empty threshold list yields an empty
/// surface.
#[derive(Debug, Default, Clone, Copy)]
pub struct OmegaWidget;

impl Widget for OmegaWidget {
    fn name(&self) -> &'static str {
        OMEGA_WIDGET
    }

    fn compute(&self, input: &WidgetInput) -> Result<WidgetOutput, WidgetError> {
        let returns = f64_array(input, "returns")?;
        let thresholds = f64_array(input, "thresholds")?;
        let surface: Vec<Value> = crate::omega::omega_surface(&returns, &thresholds)
            .into_iter()
            .map(|(threshold, value)| {
                Value::Array(vec![Value::from(threshold), json_number(value)])
            })
            .collect();
        let mut output = Map::new();
        output.insert("surface".to_string(), Value::Array(surface));
        Ok(WidgetOutput::new(Value::Object(output)))
    }
}

/// Typed loadings object for the style-box widget.
#[derive(Debug, Deserialize)]
struct StyleBoxLoadings {
    market: f64,
    size: f64,
    value: f64,
}

/// The style-box widget (A-07 surface): wraps
/// [`crate::stylebox::classify`].
///
/// Input: `{"loadings": {"market": number, "size": number,
/// "value": number}}`.
/// Output: `{"size": "small" | "mid" | "large", "style": "value" |
/// "blend" | "growth", "cell": [size, value], "name": string}`, where
/// `cell` is the row-major 3x3 index and `name` is the display label.
///
/// Edge policy follows the stylebox module: a non-finite loading is
/// rejected at the boundary (NS-23, `Loadings::new`) as malformed
/// input; thresholds are inclusive outward (`+0.25` is small/value,
/// `-0.25` is large/growth); zero loadings are the centre cell (no
/// ratio is taken, so there is no zero denominator); the market loading
/// is validated but does not move the box.
#[derive(Debug, Default, Clone, Copy)]
pub struct StyleBoxWidget;

impl Widget for StyleBoxWidget {
    fn name(&self) -> &'static str {
        STYLEBOX_WIDGET
    }

    fn compute(&self, input: &WidgetInput) -> Result<WidgetOutput, WidgetError> {
        let loadings = input
            .get("loadings")
            .ok_or_else(|| WidgetError::MalformedInput("missing `loadings`".to_string()))?;
        let loadings: StyleBoxLoadings =
            serde_json::from_value(loadings.clone()).map_err(|err| {
                WidgetError::MalformedInput(format!(
                    "`loadings` must be an object with market, size, value: {err}"
                ))
            })?;
        let loadings =
            crate::stylebox::Loadings::new(loadings.market, loadings.size, loadings.value)
                .map_err(|err| WidgetError::MalformedInput(format!("invalid loadings: {err}")))?;
        let classified = crate::stylebox::classify(&loadings);
        let (size, style) = classified.cell();
        let mut output = Map::new();
        output.insert("size".to_string(), Value::from(classified.size.label()));
        output.insert("style".to_string(), Value::from(classified.style.label()));
        output.insert(
            "cell".to_string(),
            Value::Array(vec![Value::from(size as u64), Value::from(style as u64)]),
        );
        output.insert("name".to_string(), Value::from(classified.name()));
        Ok(WidgetOutput::new(Value::Object(output)))
    }
}

/// The historical stress-replay widget (A-08 surface): wraps
/// [`crate::stress::replay`].
///
/// Input: `{"weights": {"<asset>": number, ...}, "scenario":
/// "gfc-2008" | "covid-2020" | "rates-2022"}`. Weights are return-space
/// exposures keyed by the scenario's asset names; an asset the portfolio
/// does not mention is zero-filled, and a name the scenario does not
/// cover is malformed input. Negative weights (shorts) are accepted.
///
/// Output: `{"portfolio_shock": number, "per_asset_contribution":
/// [number, ...], "worst_asset": integer | null, "drawdown_class":
/// string}`, contributions in the scenario's asset order.
///
/// Edge policy: an empty `weights` object is the all-zero portfolio, a
/// defined replay (zero shock, `worst_asset` 0 for a non-empty
/// scenario), never an error. A non-finite weight (including a JSON
/// literal that parses to infinity) is rejected by the stress module
/// (NS-23) as malformed input, never propagated.
#[derive(Debug, Default, Clone, Copy)]
pub struct StressWidget;

impl Widget for StressWidget {
    fn name(&self) -> &'static str {
        STRESS_WIDGET
    }

    fn compute(&self, input: &WidgetInput) -> Result<WidgetOutput, WidgetError> {
        let scenario_name = input
            .get("scenario")
            .and_then(Value::as_str)
            .ok_or_else(|| WidgetError::MalformedInput("missing `scenario`".to_string()))?;
        let scenario = match scenario_name {
            "gfc-2008" => crate::stress::gfc_2008(),
            "covid-2020" => crate::stress::covid_2020(),
            "rates-2022" => crate::stress::rates_2022(),
            other => {
                return Err(WidgetError::MalformedInput(format!(
                    "unknown `scenario`: {other}"
                )))
            }
        };
        let weights_value = input
            .get("weights")
            .ok_or_else(|| WidgetError::MalformedInput("missing `weights`".to_string()))?;
        let weights: BTreeMap<String, f64> = serde_json::from_value(weights_value.clone())
            .map_err(|err| {
                WidgetError::MalformedInput(format!(
                    "`weights` must be an object of numbers: {err}"
                ))
            })?;
        for name in weights.keys() {
            if scenario.index_of(name).is_none() {
                return Err(WidgetError::MalformedInput(format!(
                    "`weights` names {name}, which scenario {} does not cover",
                    scenario.name
                )));
            }
        }
        let aligned: Vec<f64> = scenario
            .assets
            .iter()
            .map(|asset| weights.get(*asset).copied().unwrap_or(0.0))
            .collect();
        let result = crate::stress::replay(&aligned, &scenario)
            .map_err(|err| WidgetError::MalformedInput(format!("stress replay failed: {err}")))?;
        Ok(WidgetOutput::new(stress_result_value(&result)))
    }
}

/// Serialize a [`crate::stress::StressResult`] as the shared stress
/// output object: `{"portfolio_shock", "per_asset_contribution",
/// "worst_asset", "drawdown_class"}`.
fn stress_result_value(result: &crate::stress::StressResult) -> Value {
    let mut output = Map::new();
    output.insert(
        "portfolio_shock".to_string(),
        json_number(result.portfolio_shock),
    );
    output.insert(
        "per_asset_contribution".to_string(),
        Value::Array(
            result
                .per_asset_contribution
                .iter()
                .map(|&c| json_number(c))
                .collect(),
        ),
    );
    output.insert(
        "worst_asset".to_string(),
        result
            .worst_asset
            .map_or(Value::Null, |index| Value::from(index as u64)),
    );
    output.insert(
        "drawdown_class".to_string(),
        Value::from(result.drawdown_class.as_str()),
    );
    Value::Object(output)
}

/// The raw-shock stress-replay widget (A-08 surface, custom scenarios):
/// wraps [`crate::stress::replay_shocks`].
///
/// Input: `{"weights": [number, ...], "shocks": [number, ...]}`, both
/// aligned and the same length. Weights are return-space exposures
/// (negative for shorts) and shocks simple returns; unlike the
/// [`StressWidget`] the shocks are caller-supplied, so any window can be
/// replayed without a named scenario.
///
/// Output: `{"portfolio_shock": number, "per_asset_contribution":
/// [number, ...], "worst_asset": integer | null, "drawdown_class":
/// string}`.
///
/// Edge policy: mismatched lengths are malformed input (the module's
/// [`crate::stress::StressError::LengthMismatch`]); empty slices are the
/// empty portfolio, a defined replay (zero shock, `worst_asset` null),
/// never an error. A non-finite weight or shock is rejected by the
/// module (NS-23) as malformed input, never propagated; JSON cannot
/// carry one anyway (an overflowing literal fails at the parse
/// boundary).
#[derive(Debug, Default, Clone, Copy)]
pub struct StressShocksWidget;

impl Widget for StressShocksWidget {
    fn name(&self) -> &'static str {
        STRESS_SHOCKS_WIDGET
    }

    fn compute(&self, input: &WidgetInput) -> Result<WidgetOutput, WidgetError> {
        let weights = f64_array(input, "weights")?;
        let shocks = f64_array(input, "shocks")?;
        let result = crate::stress::replay_shocks(&weights, &shocks)
            .map_err(|err| WidgetError::MalformedInput(format!("stress replay failed: {err}")))?;
        Ok(WidgetOutput::new(stress_result_value(&result)))
    }
}

/// The Brinson-Fachler attribution widget (A-09 surface): wraps
/// [`crate::attribution::brinson`].
///
/// Input: `{"portfolio_weights": [...], "benchmark_weights": [...],
/// "portfolio_returns": [...], "benchmark_returns": [...]}`, all four
/// slices index-aligned and the same length.
///
/// Output: `{"allocation": number, "selection": number, "interaction":
/// number, "total_active": number, "portfolio_return": number,
/// "benchmark_return": number}`.
///
/// Edge policy follows the attribution module: empty slices are defined
/// (every effect is the empty sum, `0.0`); a zero benchmark weight is
/// safe (no division); negative weights (shorts) are accepted; a length
/// mismatch and any NaN or infinity are malformed input (NS-23), never
/// propagated. A non-finite field is emitted as `null` (NS-23), never a
/// finite substitute.
#[derive(Debug, Default, Clone, Copy)]
pub struct AttributionWidget;

impl Widget for AttributionWidget {
    fn name(&self) -> &'static str {
        ATTRIBUTION_WIDGET
    }

    fn compute(&self, input: &WidgetInput) -> Result<WidgetOutput, WidgetError> {
        let portfolio_weights = f64_array(input, "portfolio_weights")?;
        let benchmark_weights = f64_array(input, "benchmark_weights")?;
        let portfolio_returns = f64_array(input, "portfolio_returns")?;
        let benchmark_returns = f64_array(input, "benchmark_returns")?;
        let brinson = crate::attribution::brinson(
            &portfolio_weights,
            &benchmark_weights,
            &portfolio_returns,
            &benchmark_returns,
        )
        .map_err(|err| WidgetError::MalformedInput(format!("attribution failed: {err}")))?;
        let mut output = Map::new();
        for (key, value) in [
            ("allocation", brinson.allocation),
            ("selection", brinson.selection),
            ("interaction", brinson.interaction),
            ("total_active", brinson.total_active),
            ("portfolio_return", brinson.portfolio_return),
            ("benchmark_return", brinson.benchmark_return),
        ] {
            output.insert(key.to_string(), json_number(value));
        }
        Ok(WidgetOutput::new(Value::Object(output)))
    }
}

/// The efficient-frontier widget (A-10 surface): wraps
/// [`crate::frontier::frontier_points`].
///
/// Input: `{"mu": [number, ...], "cov": [[number, ...], ...],
/// "n_points": integer}` with `cov` an `n x n` covariance matrix.
///
/// Output: `{"points": [[risk, return], ...]}` with `risk` the portfolio
/// standard deviation and `return` the expected return, sampled evenly
/// over the efficient half of the frontier.
///
/// Edge policy follows the frontier module: `n_points` 0 is defined (an
/// empty point list) and 1 is the minimum-variance point; an empty `mu`,
/// a covariance that is not `n x n`, a singular covariance (L-1: the
/// solve is refused), a NaN or infinity (NS-23), or a degenerate
/// frontier are malformed input carrying the module's error in the
/// message. A non-finite point is emitted as `null` (NS-23), never a
/// finite substitute.
#[derive(Debug, Default, Clone, Copy)]
pub struct FrontierWidget;

impl Widget for FrontierWidget {
    fn name(&self) -> &'static str {
        FRONTIER_WIDGET
    }

    fn compute(&self, input: &WidgetInput) -> Result<WidgetOutput, WidgetError> {
        let mu = f64_array(input, "mu")?;
        let cov_value = input
            .get("cov")
            .ok_or_else(|| WidgetError::MalformedInput("missing `cov`".to_string()))?;
        let cov: Vec<Vec<f64>> = serde_json::from_value(cov_value.clone()).map_err(|err| {
            WidgetError::MalformedInput(format!("`cov` must be a matrix of numbers: {err}"))
        })?;
        let n_points = usize_field(input, "n_points")?;
        let points = crate::frontier::frontier_points(&mu, &cov, n_points)
            .map_err(|err| WidgetError::MalformedInput(format!("frontier failed: {err}")))?;
        let points: Vec<Value> = points
            .into_iter()
            .map(|(risk, ret)| Value::Array(vec![json_number(risk), json_number(ret)]))
            .collect();
        let mut output = Map::new();
        output.insert("points".to_string(), Value::Array(points));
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

const OVERLAP_WIDGET: &str = "overlap";

/// Serialize a square matrix as rows of JSON numbers.
fn matrix_rows(matrix: &crate::overlap::Matrix) -> Vec<Value> {
    matrix
        .as_slice()
        .iter()
        .map(|row| Value::Array(row.iter().map(|&v| json_number(v)).collect()))
        .collect()
}

/// The holdings-overlap widget (A-11 surface): wraps
/// [`crate::overlap::overlap_matrix`] and
/// [`crate::overlap::jaccard_matrix`].
///
/// Input: `{"portfolios": [{"name": string, "holdings": {ticker:
/// number}}, ...]}`. `name` is optional metadata and does not affect
/// the output; matrix rows align with the input order. Weights are any
/// consistent non-negative unit (fractions or percent); each portfolio
/// is normalized before the weighted score.
///
/// Output: `{"jaccard": [[number, ...], ...], "weighted": [[number,
/// ...], ...]}`, symmetric matrices with an exact unit diagonal and
/// entries in `[0, 1]`.
///
/// Edge policy: every portfolio must hold at least one ticker with
/// finite non-negative weights summing to a positive total; any
/// violation surfaces as [`WidgetError::MalformedInput`] with the
/// typed overlap error in the message. An empty `portfolios` list is
/// defined and yields two empty matrices. JSON cannot carry non-finite
/// weights (NS-23): a `null`, boolean, or string entry is malformed
/// input.
#[derive(Debug, Default, Clone, Copy)]
pub struct OverlapWidget;

impl Widget for OverlapWidget {
    fn name(&self) -> &'static str {
        OVERLAP_WIDGET
    }

    fn compute(&self, input: &WidgetInput) -> Result<WidgetOutput, WidgetError> {
        let entries = input
            .get("portfolios")
            .and_then(Value::as_array)
            .ok_or_else(|| WidgetError::MalformedInput("missing `portfolios` array".to_string()))?;
        let mut portfolios = Vec::with_capacity(entries.len());
        for entry in entries {
            let holdings = entry
                .get("holdings")
                .ok_or_else(|| WidgetError::MalformedInput("missing `holdings`".to_string()))?;
            let holdings: crate::overlap::Holdings = serde_json::from_value(holdings.clone())
                .map_err(|err| {
                    WidgetError::MalformedInput(format!(
                        "`holdings` must be an object of numbers: {err}"
                    ))
                })?;
            portfolios.push(holdings);
        }
        let weighted = crate::overlap::overlap_matrix(&portfolios)
            .map_err(|err| WidgetError::MalformedInput(format!("overlap failed: {err}")))?;
        let jaccard = crate::overlap::jaccard_matrix(&portfolios)
            .map_err(|err| WidgetError::MalformedInput(format!("overlap failed: {err}")))?;
        let mut output = Map::new();
        output.insert("jaccard".to_string(), Value::Array(matrix_rows(&jaccard)));
        output.insert("weighted".to_string(), Value::Array(matrix_rows(&weighted)));
        Ok(WidgetOutput::new(Value::Object(output)))
    }
}

/// The tangency (maximum-Sharpe) widget (W-06 base): wraps
/// [`crate::frontier::tangency_portfolio`].
///
/// Input: `{"mu": [number, ...], "cov": [[number, ...], ...],
/// "rf": number}` with `cov` an `n x n` covariance matrix.
///
/// Output: `{"weights": [...], "expected_return": number, "variance":
/// number, "sharpe_annual": number}`: the fully invested tangency weights
/// (negative entries are shorts), the realized return and variance, and
/// the annualised Sharpe (`sqrt(252)` scaling, daily returns assumed).
///
/// Edge policy follows the frontier module: empty or mismatched inputs,
/// a non-finite value (NS-23), a singular covariance (L-1: the solve is
/// refused), or a direction summing to zero (no normalization exists)
/// make the tangency portfolio undefined, surfaced as malformed input.
/// `sharpe_annual` is `0.0` at zero volatility, and a direction summing
/// negative yields a normalized portfolio with a negative Sharpe (the
/// normalization, not the direction, is what is reported).
#[derive(Debug, Default, Clone, Copy)]
pub struct TangencyWidget;

impl Widget for TangencyWidget {
    fn name(&self) -> &'static str {
        TANGENCY_WIDGET
    }

    fn compute(&self, input: &WidgetInput) -> Result<WidgetOutput, WidgetError> {
        let mu = f64_array(input, "mu")?;
        let cov_value = input
            .get("cov")
            .ok_or_else(|| WidgetError::MalformedInput("missing `cov`".to_string()))?;
        let cov: Vec<Vec<f64>> = serde_json::from_value(cov_value.clone()).map_err(|err| {
            WidgetError::MalformedInput(format!("`cov` must be a matrix of numbers: {err}"))
        })?;
        let rf = input.get("rf").and_then(Value::as_f64).ok_or_else(|| {
            WidgetError::MalformedInput("missing or non-numeric `rf`".to_string())
        })?;
        let tangency = crate::frontier::tangency_portfolio(&mu, &cov, rf).ok_or_else(|| {
            WidgetError::MalformedInput(
                "tangency failed: empty or mismatched inputs, non-finite values, singular \
                 covariance, or a degenerate frontier"
                    .to_string(),
            )
        })?;
        let mut output = Map::new();
        output.insert(
            "weights".to_string(),
            Value::Array(tangency.weights.into_iter().map(json_number).collect()),
        );
        output.insert(
            "expected_return".to_string(),
            json_number(tangency.expected_return),
        );
        output.insert("variance".to_string(), json_number(tangency.variance));
        output.insert(
            "sharpe_annual".to_string(),
            json_number(tangency.sharpe_annual),
        );
        Ok(WidgetOutput::new(Value::Object(output)))
    }
}

/// The frontier-weights widget (W-06 allocation table): wraps
/// [`crate::frontier::frontier`].
///
/// Input: `{"mu": [number, ...], "cov": [[number, ...], ...],
/// "targets": [number, ...]}` with `cov` an `n x n` covariance matrix.
///
/// Output: `{"points": [{"target": number, "variance": number,
/// "weights": [number, ...]}, ...]}`, one entry per input target in
/// order; `target` is the realized expected return of the weights (the
/// frontier is sampled at the requested target, not exactly on it when
/// the target is off the frontier).
///
/// Edge policy follows the frontier module: an empty target list is
/// defined (an empty point list); any target that is non-finite (NS-23),
/// or an empty or mismatched `mu`/`cov`, a singular covariance (L-1), or
/// a degenerate frontier makes the whole list malformed input. A
/// single-asset universe is degenerate by construction (the frontier
/// collapses to one point and the weight solve has no unique direction),
/// so it is malformed input here as well.
#[derive(Debug, Default, Clone, Copy)]
pub struct FrontierWeightsWidget;

impl Widget for FrontierWeightsWidget {
    fn name(&self) -> &'static str {
        FRONTIER_WEIGHTS_WIDGET
    }

    fn compute(&self, input: &WidgetInput) -> Result<WidgetOutput, WidgetError> {
        let mu = f64_array(input, "mu")?;
        let cov_value = input
            .get("cov")
            .ok_or_else(|| WidgetError::MalformedInput("missing `cov`".to_string()))?;
        let cov: Vec<Vec<f64>> = serde_json::from_value(cov_value.clone()).map_err(|err| {
            WidgetError::MalformedInput(format!("`cov` must be a matrix of numbers: {err}"))
        })?;
        let targets = f64_array(input, "targets")?;
        let points = crate::frontier::frontier(&mu, &cov, &targets).ok_or_else(|| {
            WidgetError::MalformedInput(
                "frontier weights failed: empty or mismatched inputs, non-finite targets, \
                 singular covariance, or a degenerate frontier"
                    .to_string(),
            )
        })?;
        let points: Vec<Value> = points
            .into_iter()
            .map(|point| {
                let mut row = Map::new();
                row.insert("target".to_string(), json_number(point.target));
                row.insert("variance".to_string(), json_number(point.variance));
                row.insert(
                    "weights".to_string(),
                    Value::Array(point.weights.into_iter().map(json_number).collect()),
                );
                Value::Object(row)
            })
            .collect();
        let mut output = Map::new();
        output.insert("points".to_string(), Value::Array(points));
        Ok(WidgetOutput::new(Value::Object(output)))
    }
}

/// The momentum-signal widget (W-16 base, single asset): wraps
/// [`crate::momentum::relative_strength`] with
/// [`crate::momentum::momentum_signal`].
///
/// Input: `{"asset": [number, ...], "benchmark": [number, ...],
/// "window": integer}`. The [`MomentumWidget`] ranks a set by the latest
/// score; this widget exposes the whole relative-strength series of one
/// asset plus its latest signal.
///
/// Output: `{"relative_strength": [number, ...], "signal": number}`,
/// one series value per observation with a full lookback.
///
/// Edge policy follows the momentum module: empty series, `window` 0,
/// or `window` at or beyond the aligned length yields an empty series and
/// `signal` `0.0` (no evidence is neutral, not negative); unequal
/// lengths use the common prefix; a zero benchmark base or current price
/// is `0.0` (L-1), never a division; a NaN propagates (NS-23) and JSON
/// emits it as `null`, never a finite substitute.
#[derive(Debug, Default, Clone, Copy)]
pub struct MomentumSignalWidget;

impl Widget for MomentumSignalWidget {
    fn name(&self) -> &'static str {
        MOMENTUM_SIGNAL_WIDGET
    }

    fn compute(&self, input: &WidgetInput) -> Result<WidgetOutput, WidgetError> {
        let asset = f64_array(input, "asset")?;
        let benchmark = f64_array(input, "benchmark")?;
        let window = usize_field(input, "window")?;
        let series = crate::momentum::relative_strength(&asset, &benchmark, window);
        let signal = crate::momentum::momentum_signal(&asset, &benchmark, window);
        let mut output = Map::new();
        output.insert(
            "relative_strength".to_string(),
            Value::Array(series.into_iter().map(json_number).collect()),
        );
        output.insert("signal".to_string(), json_number(signal));
        Ok(WidgetOutput::new(Value::Object(output)))
    }
}

/// The relative style-cells widget (A-07 surface): wraps
/// [`crate::stylebox::style_cells`].
///
/// Input: `{"loadings": [[size, value], ...]}`, one `(SMB beta, HML
/// beta)` pair per fund. The [`StyleBoxWidget`] places one portfolio
/// against a fixed threshold; this widget places a whole fund set by
/// terciles of its own loadings.
///
/// Output: `{"cells": [[size, value], ...], "names": [string, ...]}`,
/// aligned with the input order; `names` is the 3x3 display label of
/// each cell ([`crate::stylebox::cell_name`]).
///
/// Edge policy follows the stylebox module: an empty set is an empty
/// result (no cells); a non-finite loading is rejected at the boundary
/// (NS-23) as malformed input, never sorted into a bucket; ties take
/// the outer bucket and the low branch is tested first, so all-equal
/// loadings place every entry in bucket 0.
#[derive(Debug, Default, Clone, Copy)]
pub struct StyleCellsWidget;

impl Widget for StyleCellsWidget {
    fn name(&self) -> &'static str {
        STYLE_CELLS_WIDGET
    }

    fn compute(&self, input: &WidgetInput) -> Result<WidgetOutput, WidgetError> {
        let loadings = input
            .get("loadings")
            .ok_or_else(|| WidgetError::MalformedInput("missing `loadings`".to_string()))?;
        let loadings: Vec<(f64, f64)> =
            serde_json::from_value(loadings.clone()).map_err(|err| {
                WidgetError::MalformedInput(format!(
                    "`loadings` must be an array of [size, value] pairs: {err}"
                ))
            })?;
        let cells = crate::stylebox::style_cells(&loadings)
            .map_err(|err| WidgetError::MalformedInput(format!("invalid loadings: {err}")))?;
        let mut names = Vec::with_capacity(cells.len());
        let mut rows = Vec::with_capacity(cells.len());
        for (size, value) in cells {
            names.push(Value::from(crate::stylebox::cell_name(size, value)));
            rows.push(Value::Array(vec![
                Value::from(size as u64),
                Value::from(value as u64),
            ]));
        }
        let mut output = Map::new();
        output.insert("cells".to_string(), Value::Array(rows));
        output.insert("names".to_string(), Value::Array(names));
        Ok(WidgetOutput::new(Value::Object(output)))
    }
}

/// The inverse-normal (probit) widget: wraps [`crate::tail::probit`].
///
/// Input: `{"p": [number, ...]}`, probabilities.
/// Output: `{"z": [number | null, ...]}`, the standard-normal quantile
/// of each probability, aligned with the input.
///
/// Edge policy follows the tail module: `p <= 0` maps to negative
/// infinity and `p >= 1` to positive infinity (the quantile is
/// unbounded at the boundary, NS-11: the input is not clamped into
/// `(0, 1)`); a NaN `p` is NaN. JSON cannot carry a non-finite number,
/// so those entries are emitted as `null` (NS-23), never a finite
/// substitute.
#[derive(Debug, Default, Clone, Copy)]
pub struct ProbitWidget;

impl Widget for ProbitWidget {
    fn name(&self) -> &'static str {
        PROBIT_WIDGET
    }

    fn compute(&self, input: &WidgetInput) -> Result<WidgetOutput, WidgetError> {
        let probabilities = f64_array(input, "p")?;
        let z: Vec<Value> = probabilities
            .into_iter()
            .map(|p| json_number(crate::tail::probit(p)))
            .collect();
        let mut output = Map::new();
        output.insert("z".to_string(), Value::Array(z));
        Ok(WidgetOutput::new(Value::Object(output)))
    }
}

/// The historical-VaR widget (A-05 surface): wraps
/// [`crate::tail::historical_var`].
///
/// Input: `{"returns": [number, ...], "confidence": number}`.
/// Output: `{"var": number | null}`, the empirical loss quantile
/// (positive = loss, the crate convention). The [`TailVarWidget`]
/// estimates the same quantity from fitted moments; this widget takes it
/// directly from the observed order statistics.
///
/// Edge policy follows the tail module: an empty series is malformed
/// input (the module's `VarError::Empty`); `confidence` is not clamped
/// (NS-11), but the rank is confined to the sample support, so a value
/// outside `(0, 1)` returns an observed extreme rather than an
/// extrapolation; a NaN confidence propagates (for `n >= 2`). A
/// non-finite observation or estimate is emitted as `null` (NS-23),
/// never a finite substitute.
#[derive(Debug, Default, Clone, Copy)]
pub struct HistoricalVarWidget;

impl Widget for HistoricalVarWidget {
    fn name(&self) -> &'static str {
        HISTORICAL_VAR_WIDGET
    }

    fn compute(&self, input: &WidgetInput) -> Result<WidgetOutput, WidgetError> {
        let returns = f64_array(input, "returns")?;
        let confidence = input
            .get("confidence")
            .and_then(Value::as_f64)
            .ok_or_else(|| {
                WidgetError::MalformedInput("missing or non-numeric `confidence`".to_string())
            })?;
        let var = crate::tail::historical_var(&returns, confidence).map_err(|err| {
            WidgetError::MalformedInput(format!("historical VaR failed: {err:?}"))
        })?;
        let mut output = Map::new();
        output.insert("var".to_string(), json_number(var));
        Ok(WidgetOutput::new(Value::Object(output)))
    }
}

/// The per-asset rolling-beta heatmap widget (A-04 surface): wraps
/// [`crate::rolling::rolling_beta_heatmap`].
///
/// Input: `{"assets": [[number, ...], ...], "benchmark": [number, ...],
/// "window": integer}`, one return series per asset.
/// Output: `{"beta": [[number | null, ...], ...]}`, one row per asset in
/// input order and one column per full window. The [`RollingBetaWidget`]
/// is one asset against the benchmark; this widget stacks the whole
/// universe into the heatmap rows.
///
/// Edge policy follows the rolling module: `window` 0, 1, or longer
/// than the common prefix yields empty rows; unequal series lengths use
/// the common prefix; a constant benchmark window yields `0.0` (L-1).
/// An empty asset list is an empty matrix. A non-finite estimate is
/// emitted as `null` (NS-23), never a finite substitute.
#[derive(Debug, Default, Clone, Copy)]
pub struct RollingHeatmapWidget;

impl Widget for RollingHeatmapWidget {
    fn name(&self) -> &'static str {
        ROLLING_HEATMAP_WIDGET
    }

    fn compute(&self, input: &WidgetInput) -> Result<WidgetOutput, WidgetError> {
        let assets: Vec<Vec<f64>> = input
            .get("assets")
            .ok_or_else(|| WidgetError::MalformedInput("missing `assets`".to_string()))
            .and_then(|value| {
                serde_json::from_value(value.clone()).map_err(|err| {
                    WidgetError::MalformedInput(format!(
                        "`assets` must be an array of number arrays: {err}"
                    ))
                })
            })?;
        let benchmark = f64_array(input, "benchmark")?;
        let window = usize_field(input, "window")?;
        let refs: Vec<&[f64]> = assets.iter().map(Vec::as_slice).collect();
        let heatmap = crate::rolling::rolling_beta_heatmap(&refs, &benchmark, window);
        let rows: Vec<Value> = heatmap
            .into_iter()
            .map(|row| Value::Array(row.into_iter().map(json_number).collect()))
            .collect();
        let mut output = Map::new();
        output.insert("beta".to_string(), Value::Array(rows));
        Ok(WidgetOutput::new(Value::Object(output)))
    }
}
