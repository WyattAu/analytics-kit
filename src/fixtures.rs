//! Golden-fixture harness (N-02): record independent reference outputs,
//! replay them against this crate's implementation, and report
//! conformance.
//!
//! The pattern generalizes the trade-tester M0 differential testbed: the
//! expected values come from an INDEPENDENT reference implementation,
//! are stored as fixtures, and both sides are compared under a
//! documented tolerance. Neither implementation is trusted; agreement is
//! the acceptance gate.
//!
//! ## Fixture format
//!
//! A fixture is an `estate.data` envelope (`fmt: estate.data`, `ver: 1`,
//! `kind: quant.fixture.v1`) per the estate data standard, matching the
//! fixtures already in `tests/fixtures/`. The payload of a RECORDED
//! fixture is:
//!
//! ```json
//! {
//!   "name": "hhi-basic",
//!   "reference": { "implementation": "python", "version": "1" },
//!   "tolerance": { "atol": 0.0, "rtol": 0.0 },
//!   "cases": [
//!     { "name": "concentrated", "input": [6000, 3000, 1000], "expected": 46000000 }
//!   ]
//! }
//! ```
//!
//! `reference` is required: NUMERIC-STANDARD NS-27 says a fixture
//! regenerated from the implementation under test is not a pinning test,
//! so a recorded fixture names the independent implementation and its
//! version. Fixtures are test artifacts, not runtime state, so the
//! envelope carries `updated_at` only when the recorder is given one;
//! the version that matters for a fixture is the reference version.
//!
//! ## Comparison policy (NUMERIC-STANDARD)
//!
//! - NS-19: integer and string leaves are compared exactly; `f64` leaves
//!   use the fixture tolerance. `==` is only used for the exact case
//!   and for special-value classification.
//! - NS-20/NS-22: the tolerance is the combined form
//!   `|actual - expected| <= atol + rtol * |expected|`, never a single
//!   global epsilon.
//! - NS-23: non-finite values are rejected and never compared.
//! - NS-24: a tolerance states what it discriminates; the recorder
//!   carries it next to the cases it applies to.

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use serde::Deserialize;
use serde_json::{json, Map, Value};

/// Envelope kind of a quant fixture.
pub const FIXTURE_KIND: &str = "quant.fixture.v1";
/// Envelope version this harness reads and writes.
pub const FIXTURE_VERSION: u32 = 1;

/// Fixture loading, recording, and replay errors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FixtureError {
    /// Not an estate.data envelope (`fmt` missing or wrong).
    NotEnvelope,
    /// Envelope version is not supported by this harness.
    UnsupportedVersion(u32),
    /// Envelope kind is not [`FIXTURE_KIND`].
    WrongKind(String),
    /// JSON could not be parsed, or the payload is not a recorded fixture.
    Malformed,
    /// A required envelope or payload field is missing.
    MissingField(String),
    /// A value was not the expected JSON type.
    WrongType(String),
    /// Tolerance is negative or non-finite.
    InvalidTolerance,
}

impl core::fmt::Display for FixtureError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::NotEnvelope => write!(f, "not an estate.data envelope"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported fixture version: {v}"),
            Self::WrongKind(k) => write!(f, "not a quant fixture: kind {k}"),
            Self::Malformed => write!(f, "malformed fixture JSON or payload"),
            Self::MissingField(p) => write!(f, "missing field: {p}"),
            Self::WrongType(p) => write!(f, "wrong type at: {p}"),
            Self::InvalidTolerance => write!(f, "tolerance must be finite and non-negative"),
        }
    }
}

impl std::error::Error for FixtureError {}

/// The independent implementation that produced a fixture's expected
/// values, and its version (NS-27 provenance).
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct Reference {
    /// Implementation name, e.g. `python` or `numpy`.
    pub implementation: String,
    /// Version or revision of that implementation.
    pub version: String,
}

impl Reference {
    /// Name an independent reference implementation and its version.
    #[must_use]
    pub fn new(implementation: &str, version: &str) -> Self {
        Self {
            implementation: implementation.to_string(),
            version: version.to_string(),
        }
    }
}

/// Per-fixture tolerance for `f64` leaves, in the NS-20 combined form.
#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
pub struct Tolerance {
    /// Absolute component: dominates near zero.
    pub atol: f64,
    /// Relative component: dominates at large magnitudes.
    pub rtol: f64,
}

impl Tolerance {
    /// Bit-exact comparison (integer domains, NS-R7).
    pub const EXACT: Self = Self {
        atol: 0.0,
        rtol: 0.0,
    };

    /// Build a combined tolerance.
    #[must_use]
    pub const fn new(atol: f64, rtol: f64) -> Self {
        Self { atol, rtol }
    }

    /// Reject negative or non-finite tolerances.
    ///
    /// # Errors
    /// [`FixtureError::InvalidTolerance`] when a component is negative
    /// or not finite.
    pub fn validate(self) -> Result<(), FixtureError> {
        if !self.atol.is_finite() || !self.rtol.is_finite() || self.atol < 0.0 || self.rtol < 0.0 {
            return Err(FixtureError::InvalidTolerance);
        }
        Ok(())
    }

    /// Classify `actual` against `expected` per NS-19/NS-20/NS-23.
    ///
    /// `Equal` is exact equality (legal per NS-19 for replay of the same
    /// computation and for special values); `Within` satisfies the
    /// combined bound; `Outside` does not; `NonFinite` means one side is
    /// NaN or infinite and the comparison is refused.
    #[must_use]
    #[allow(clippy::float_cmp)] // NS-19: == is the exact-case classification, not an approximation
    pub fn classify(self, expected: f64, actual: f64) -> Outcome {
        if !expected.is_finite() || !actual.is_finite() {
            return Outcome::NonFinite;
        }
        if expected == actual {
            return Outcome::Equal;
        }
        let bound = self.atol + self.rtol * expected.abs();
        if (actual - expected).abs() <= bound {
            Outcome::Within
        } else {
            Outcome::Outside
        }
    }
}

impl Default for Tolerance {
    fn default() -> Self {
        Self::EXACT
    }
}

/// One comparison outcome.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Outcome {
    /// Bit-identical (exact comparison).
    Equal,
    /// Within the documented tolerance.
    Within,
    /// Outside the documented tolerance.
    Outside,
    /// A non-finite value was refused (NS-23).
    NonFinite,
}

impl Outcome {
    /// Whether the outcome conforms.
    #[must_use]
    pub fn conforms(self) -> bool {
        matches!(self, Self::Equal | Self::Within)
    }
}

/// One diverging leaf comparison.
#[derive(Debug, Clone, PartialEq)]
pub struct Mismatch {
    /// Case name from the fixture.
    pub case: String,
    /// JSON path of the leaf, e.g. `$.underwater[3]`.
    pub path: String,
    /// Reference value (or `null` when the actual side has an extra value).
    pub expected: Value,
    /// Replayed value (or `null` when the expected side has an extra value).
    pub actual: Value,
    /// Classification of the comparison.
    pub outcome: Outcome,
}

/// Conformance summary of one replay.
#[derive(Debug, Clone, PartialEq)]
pub struct ConformanceReport {
    cases: usize,
    failed_cases: usize,
    comparisons: usize,
    conformed: usize,
    mismatches: Vec<Mismatch>,
}

impl ConformanceReport {
    /// Number of cases replayed.
    #[must_use]
    pub fn cases(&self) -> usize {
        self.cases
    }

    /// Number of cases with at least one mismatch.
    #[must_use]
    pub fn failed_cases(&self) -> usize {
        self.failed_cases
    }

    /// Number of leaf comparisons performed.
    #[must_use]
    pub fn comparisons(&self) -> usize {
        self.comparisons
    }

    /// Number of leaf comparisons that conformed.
    #[must_use]
    pub fn conformed(&self) -> usize {
        self.conformed
    }

    /// The mismatches, in replay order.
    #[must_use]
    pub fn mismatches(&self) -> &[Mismatch] {
        &self.mismatches
    }

    /// Conformance rate in `[0.0, 1.0]`.
    ///
    /// A replay with no comparisons scores `0.0`, not a vacuous `1.0`:
    /// an empty fixture proves nothing (the trade-tester differential
    /// asserts `candidates > 0` for the same reason).
    #[must_use]
    #[allow(clippy::cast_precision_loss)] // a conformance ratio does not need exact integer precision
    pub fn conformance(&self) -> f64 {
        if self.comparisons == 0 {
            0.0
        } else {
            self.conformed as f64 / self.comparisons as f64
        }
    }

    /// Conformance as a percentage.
    #[must_use]
    pub fn conformance_pct(&self) -> f64 {
        self.conformance() * 100.0
    }

    /// Whether every comparison conformed and at least one ran.
    #[must_use]
    pub fn is_fully_conformant(&self) -> bool {
        self.comparisons > 0 && self.mismatches.is_empty()
    }

    /// Whether the conformance rate reaches `min_rate`.
    #[must_use]
    pub fn meets(&self, min_rate: f64) -> bool {
        self.conformance() >= min_rate
    }
}

impl core::fmt::Display for ConformanceReport {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "conformance {}/{} ({:.2}%), {} case(s), {} failed",
            self.conformed,
            self.comparisons,
            self.conformance_pct(),
            self.cases,
            self.failed_cases
        )
    }
}

/// A parsed fixture envelope.
#[derive(Debug, Clone, PartialEq)]
pub struct Fixture {
    ver: u32,
    kind: String,
    updated_at: Option<String>,
    data: Value,
}

impl Fixture {
    /// Parse and validate a fixture envelope from JSON text.
    ///
    /// The envelope must be `fmt: estate.data`, `ver: 1`, and
    /// `kind: quant.fixture.v1`; a newer `ver` is rejected rather than
    /// guessed at (estate data standard, rule 3).
    ///
    /// # Errors
    /// [`FixtureError::Malformed`] on invalid JSON,
    /// [`FixtureError::NotEnvelope`] when `fmt` is not `estate.data`,
    /// [`FixtureError::UnsupportedVersion`] for a version this harness
    /// does not know, [`FixtureError::WrongKind`] for another payload
    /// kind, and [`FixtureError::MissingField`] for a missing header.
    pub fn from_json_str(s: &str) -> Result<Self, FixtureError> {
        let root: Value = serde_json::from_str(s).map_err(|_| FixtureError::Malformed)?;
        Self::from_value(&root)
    }

    /// Parse and validate a fixture envelope from a JSON value.
    ///
    /// # Errors
    /// Same as [`Fixture::from_json_str`].
    pub fn from_value(root: &Value) -> Result<Self, FixtureError> {
        let obj = root.as_object().ok_or(FixtureError::Malformed)?;
        if obj.get("fmt").and_then(Value::as_str) != Some("estate.data") {
            return Err(FixtureError::NotEnvelope);
        }
        let ver = obj
            .get("ver")
            .and_then(Value::as_u64)
            .ok_or_else(|| FixtureError::MissingField("ver".to_string()))?;
        let ver = u32::try_from(ver).map_err(|_| FixtureError::UnsupportedVersion(u32::MAX))?;
        if ver != FIXTURE_VERSION {
            return Err(FixtureError::UnsupportedVersion(ver));
        }
        let kind = obj
            .get("kind")
            .and_then(Value::as_str)
            .ok_or_else(|| FixtureError::MissingField("kind".to_string()))?;
        if kind != FIXTURE_KIND {
            return Err(FixtureError::WrongKind(kind.to_string()));
        }
        let data = obj
            .get("data")
            .cloned()
            .ok_or_else(|| FixtureError::MissingField("data".to_string()))?;
        if !data.is_object() {
            return Err(FixtureError::WrongType("data".to_string()));
        }
        let updated_at = obj
            .get("updated_at")
            .or_else(|| obj.get("updatedAt")) // legacy fixtures use camelCase
            .and_then(Value::as_str)
            .map(ToString::to_string);
        Ok(Self {
            ver,
            kind: kind.to_string(),
            updated_at,
            data,
        })
    }

    /// Envelope version.
    #[must_use]
    pub fn ver(&self) -> u32 {
        self.ver
    }

    /// Envelope kind.
    #[must_use]
    pub fn kind(&self) -> &str {
        &self.kind
    }

    /// Envelope timestamp, when the fixture carries one.
    #[must_use]
    pub fn updated_at(&self) -> Option<&str> {
        self.updated_at.as_deref()
    }

    /// The payload.
    #[must_use]
    pub fn data(&self) -> &Value {
        &self.data
    }

    /// Serialize the envelope back to JSON text.
    ///
    /// Keys are emitted in sorted order (`serde_json`'s map is a
    /// `BTreeMap`), so identical fixtures serialize to identical bytes.
    #[must_use]
    pub fn to_json_string(&self) -> String {
        let mut root = Map::new();
        root.insert("fmt".to_string(), json!("estate.data"));
        root.insert("ver".to_string(), json!(self.ver));
        root.insert("kind".to_string(), json!(self.kind));
        if let Some(updated_at) = &self.updated_at {
            root.insert("updated_at".to_string(), json!(updated_at));
        }
        root.insert("data".to_string(), self.data.clone());
        serde_json::to_string_pretty(&Value::Object(root)).unwrap_or_default()
    }

    /// Start recording a fixture from an independent reference
    /// implementation (NS-27).
    #[must_use]
    pub fn record(name: &str, reference: Reference) -> FixtureRecorder {
        FixtureRecorder {
            name: name.to_string(),
            reference,
            tolerance: Tolerance::EXACT,
            updated_at: None,
            cases: Vec::new(),
        }
    }

    /// Replay every recorded case through `f` and report conformance.
    ///
    /// `f` receives the case `input` and returns the implementation's
    /// output, or an error (a case-level mismatch). Leaf values are
    /// compared per the fixture's [`Tolerance`] and the module-level
    /// policy.
    ///
    /// # Errors
    /// [`FixtureError::Malformed`] when the payload is not a recorded
    /// fixture (missing `cases`/`reference`), and
    /// [`FixtureError::InvalidTolerance`] when the fixture's tolerance is
    /// negative or non-finite.
    pub fn replay<F, E>(&self, mut f: F) -> Result<ConformanceReport, FixtureError>
    where
        F: FnMut(&Value) -> Result<Value, E>,
        E: core::fmt::Display,
    {
        let payload: FixturePayload =
            serde_json::from_value(self.data.clone()).map_err(|_| FixtureError::Malformed)?;
        payload.tolerance.validate()?;
        let mut builder = ReportBuilder::new(payload.cases.len());
        for case in &payload.cases {
            let before = builder.mismatches.len();
            match f(&case.input) {
                Ok(actual) => compare_value(
                    &case.name,
                    "$",
                    &case.expected,
                    &actual,
                    payload.tolerance,
                    &mut builder,
                ),
                Err(err) => builder.push(Mismatch {
                    case: case.name.clone(),
                    path: "$".to_string(),
                    expected: case.expected.clone(),
                    actual: Value::String(format!("<error: {err}>")),
                    outcome: Outcome::Outside,
                }),
            }
            if builder.mismatches.len() > before {
                builder.failed_cases += 1;
            }
        }
        Ok(builder.finish())
    }
}

/// Builder returned by [`Fixture::record`].
#[derive(Debug, Clone, PartialEq)]
pub struct FixtureRecorder {
    name: String,
    reference: Reference,
    tolerance: Tolerance,
    updated_at: Option<String>,
    cases: Vec<Value>,
}

impl FixtureRecorder {
    /// Set the tolerance applied to every `f64` leaf (NS-20 form).
    #[must_use]
    pub fn tolerance(mut self, tolerance: Tolerance) -> Self {
        self.tolerance = tolerance;
        self
    }

    /// Stamp the envelope timestamp (the harness carries no clock).
    #[must_use]
    pub fn updated_at(mut self, timestamp: &str) -> Self {
        self.updated_at = Some(timestamp.to_string());
        self
    }

    /// Record one reference case: the input and the reference output.
    #[must_use]
    pub fn case(mut self, name: &str, input: Value, expected: Value) -> Self {
        let mut case = Map::new();
        case.insert("name".to_string(), json!(name));
        case.insert("input".to_string(), input);
        case.insert("expected".to_string(), expected);
        self.cases.push(Value::Object(case));
        self
    }

    /// Finish the fixture.
    #[must_use]
    pub fn build(self) -> Fixture {
        let data = json!({
            "name": self.name,
            "reference": {
                "implementation": self.reference.implementation,
                "version": self.reference.version,
            },
            "tolerance": { "atol": self.tolerance.atol, "rtol": self.tolerance.rtol },
            "cases": self.cases,
        });
        Fixture {
            ver: FIXTURE_VERSION,
            kind: FIXTURE_KIND.to_string(),
            updated_at: self.updated_at,
            data,
        }
    }

    /// Finish and serialize (the `record -> serialize` half of the
    /// harness).
    #[must_use]
    pub fn to_json_string(&self) -> String {
        self.clone().build().to_json_string()
    }
}

/// Recorded payload shape.
#[derive(Debug, Deserialize)]
struct FixturePayload {
    #[allow(dead_code)] // provenance is for the human reading the fixture
    name: String,
    #[allow(dead_code)]
    reference: Reference,
    #[serde(default)]
    tolerance: Tolerance,
    cases: Vec<FixtureCase>,
}

#[derive(Debug, Deserialize)]
struct FixtureCase {
    name: String,
    input: Value,
    expected: Value,
}

/// Accumulates leaf comparisons into a report.
struct ReportBuilder {
    cases: usize,
    failed_cases: usize,
    comparisons: usize,
    conformed: usize,
    mismatches: Vec<Mismatch>,
}

impl ReportBuilder {
    fn new(cases: usize) -> Self {
        Self {
            cases,
            failed_cases: 0,
            comparisons: 0,
            conformed: 0,
            mismatches: Vec::new(),
        }
    }

    fn push(&mut self, mismatch: Mismatch) {
        self.comparisons += 1;
        if mismatch.outcome.conforms() {
            self.conformed += 1;
        } else {
            self.mismatches.push(mismatch);
        }
    }

    fn finish(self) -> ConformanceReport {
        ConformanceReport {
            cases: self.cases,
            failed_cases: self.failed_cases,
            comparisons: self.comparisons,
            conformed: self.conformed,
            mismatches: self.mismatches,
        }
    }
}

/// Compare `expected` (reference) against `actual` (replayed) leaf by leaf.
fn compare_value(
    case: &str,
    path: &str,
    expected: &Value,
    actual: &Value,
    tolerance: Tolerance,
    out: &mut ReportBuilder,
) {
    match (expected, actual) {
        (Value::Object(e), Value::Object(a)) => {
            for (key, ev) in e {
                let child = format!("{path}.{key}");
                match a.get(key) {
                    Some(av) => compare_value(case, &child, ev, av, tolerance, out),
                    None => out.push(Mismatch {
                        case: case.to_string(),
                        path: child,
                        expected: ev.clone(),
                        actual: Value::Null,
                        outcome: Outcome::Outside,
                    }),
                }
            }
            for (key, av) in a {
                if !e.contains_key(key) {
                    out.push(Mismatch {
                        case: case.to_string(),
                        path: format!("{path}.{key}"),
                        expected: Value::Null,
                        actual: av.clone(),
                        outcome: Outcome::Outside,
                    });
                }
            }
        }
        (Value::Array(e), Value::Array(a)) => {
            for (i, (ev, av)) in e.iter().zip(a.iter()).enumerate() {
                compare_value(case, &format!("{path}[{i}]"), ev, av, tolerance, out);
            }
            for (i, ev) in e.iter().enumerate().skip(a.len()) {
                out.push(Mismatch {
                    case: case.to_string(),
                    path: format!("{path}[{i}]"),
                    expected: ev.clone(),
                    actual: Value::Null,
                    outcome: Outcome::Outside,
                });
            }
            for (i, av) in a.iter().enumerate().skip(e.len()) {
                out.push(Mismatch {
                    case: case.to_string(),
                    path: format!("{path}[{i}]"),
                    expected: Value::Null,
                    actual: av.clone(),
                    outcome: Outcome::Outside,
                });
            }
        }
        (Value::Number(e), Value::Number(a)) => out.push(Mismatch {
            case: case.to_string(),
            path: path.to_string(),
            expected: Value::Number(e.clone()),
            actual: Value::Number(a.clone()),
            outcome: number_outcome(e, a, tolerance),
        }),
        (Value::String(e), Value::String(a)) => out.push(Mismatch {
            case: case.to_string(),
            path: path.to_string(),
            expected: Value::String(e.clone()),
            actual: Value::String(a.clone()),
            outcome: exact_outcome(e == a),
        }),
        (Value::Bool(e), Value::Bool(a)) => out.push(Mismatch {
            case: case.to_string(),
            path: path.to_string(),
            expected: Value::Bool(*e),
            actual: Value::Bool(*a),
            outcome: exact_outcome(e == a),
        }),
        (Value::Null, Value::Null) => out.push(Mismatch {
            case: case.to_string(),
            path: path.to_string(),
            expected: Value::Null,
            actual: Value::Null,
            outcome: Outcome::Equal,
        }),
        _ => out.push(Mismatch {
            case: case.to_string(),
            path: path.to_string(),
            expected: expected.clone(),
            actual: actual.clone(),
            outcome: Outcome::Outside,
        }),
    }
}

fn exact_outcome(equal: bool) -> Outcome {
    if equal {
        Outcome::Equal
    } else {
        Outcome::Outside
    }
}

/// Integer leaves stay exact (NS-19/NS-R7); anything else falls back to
/// the tolerance.
fn number_outcome(
    expected: &serde_json::Number,
    actual: &serde_json::Number,
    tolerance: Tolerance,
) -> Outcome {
    if let (Some(e), Some(a)) = (expected.as_i64(), actual.as_i64()) {
        return exact_outcome(e == a);
    }
    if let (Some(e), Some(a)) = (expected.as_u64(), actual.as_u64()) {
        return exact_outcome(e == a);
    }
    match (expected.as_f64(), actual.as_f64()) {
        (Some(e), Some(a)) => tolerance.classify(e, a),
        _ => Outcome::Outside,
    }
}
