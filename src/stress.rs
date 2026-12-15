//! Stress testing (A-08): historical shock replay against a portfolio.
//!
//! A scenario is a named set of simple return shocks over a historical
//! window. Replaying it against a portfolio applies the shocks
//! multiplicatively and reports the additive return-space result:
//!
//! ```text
//! contribution_i = w_i * shock_i
//! portfolio_shock = sum_i contribution_i
//! stressed_value  = value * (1 + portfolio_shock)
//! ```
//!
//! ## Shock application policy
//!
//! - A shock is a simple (arithmetic) return over the scenario window,
//!   `shock_i = P_end_i / P_start_i - 1`, never a log return. It is
//!   applied once to the start-of-window weights: no rebalancing inside
//!   the window, no compounding across the window, and no interaction
//!   terms between assets. The portfolio result is the weighted sum of
//!   the per-asset shocks, so the decomposition is linear in weights and
//!   in shocks and the contributions sum exactly to the portfolio shock.
//! - Returns are `f64` (NUMERIC-STANDARD NS-7) and are compared under the
//!   combined tolerance form of NS-20; the golden fixture uses
//!   `atol = 1e-9`, `rtol = 1e-12`. The absolute term is set by the
//!   precision of the inputs: tape-derived shocks are rounded to `1e-8`
//!   (the tapes store prices at scale `1e8`), documented approximations
//!   are rounded to `0.01`.
//! - Weights are return-space exposures: portfolio fractions or factor
//!   loadings. They may be negative (shorts) and need not sum to one.
//!   Holdings weights in basis points are a different domain (see
//!   [`crate::concentration`]).
//! - Non-finite weights or shocks are rejected at the boundary (NS-23);
//!   a length mismatch is an error, never a silent truncation.
//! - Money: this module accepts and returns no money amounts. A caller
//!   applying a shock to a balance converts at the boundary to its
//!   fixed-point type with an explicit rounding mode (NS-3, NS-14); the
//!   `f64` return never becomes stored money.
//!
//! ## Scenario provenance
//!
//! `/fast/quant-data` tapes (daily OHLCV) start 2021-12-10, so 2008 and
//! COVID-2020 predate the tape window and their per-asset shocks are
//! documented approximations, not exact historical series. The 2022
//! window is inside the tapes and is derived from them. Fama-French
//! daily factors cover all three windows, so the factor-basis variants
//! of every scenario are real data.
//!
//! | Scenario | Window | Basis | Provenance |
//! |---|---|---|---|
//! | `gfc-2008` | 2007-10-09..2009-03-09 | asset | approximate |
//! | `gfc-2008-factor` | 2007-10-09..2009-03-09 | factor | FF daily factors |
//! | `covid-2020` | 2020-02-19..2020-03-23 | asset | approximate |
//! | `covid-2020-factor` | 2020-02-19..2020-03-23 | factor | FF daily factors |
//! | `rates-2022` | 2022-01-03..2022-10-12 | asset | tapes |
//! | `rates-2022-factor` | 2022-01-03..2022-10-12 | factor | FF daily factors |
//!
//! Windows are peak-to-trough: the S&P 500 peak and trough dates of each
//! episode (2008 GFC, COVID crash, 2022 rates drawdown).

use alloc::vec::Vec;

/// Upper bound of the `Mild` loss band (exclusive): a 5% loss is
/// `Moderate`.
pub const MILD_LOSS: f64 = 0.05;
/// Upper bound of the `Moderate` loss band (exclusive): a 15% loss is
/// `Severe`.
pub const MODERATE_LOSS: f64 = 0.15;
/// Upper bound of the `Severe` loss band (exclusive): a 30% loss is
/// `Extreme`.
pub const SEVERE_LOSS: f64 = 0.30;

/// How a scenario's shock vector is interpreted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ShockBasis {
    /// One simple return shock per named asset; weights are portfolio
    /// fractions.
    Asset,
    /// One simple return shock per named factor; weights are factor
    /// exposures (loadings).
    Factor,
}

impl ShockBasis {
    /// Stable lowercase name (`asset` / `factor`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Asset => "asset",
            Self::Factor => "factor",
        }
    }
}

/// Where a scenario's numbers come from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Provenance {
    /// Derived from a real dataset (market tapes or factor series); the
    /// scenario's `source` field names the dataset and window.
    Tape,
    /// Documented approximate magnitude, rounded from published
    /// figures: not an exact historical series.
    Approximate,
}

impl Provenance {
    /// Stable lowercase name (`tape` / `approximate`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Tape => "tape",
            Self::Approximate => "approximate",
        }
    }
}

/// A named historical scenario: a shock vector over a documented
/// window, with its sources.
///
/// `assets` names what each shock applies to: tickers for
/// [`ShockBasis::Asset`], factor names for [`ShockBasis::Factor`].
/// `assets` and `shocks` are aligned by index.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScenarioSpec<'a> {
    /// Stable scenario name, e.g. `gfc-2008`.
    pub name: &'a str,
    /// Historical window, `YYYY-MM-DD..YYYY-MM-DD`.
    pub window: &'a str,
    /// Where the numbers came from (dataset, window, rounding).
    pub source: &'a str,
    /// Whether `shocks` are per-asset returns or per-factor returns.
    pub basis: ShockBasis,
    /// Whether the numbers are data-derived or documented
    /// approximations.
    pub provenance: Provenance,
    /// Asset tickers (asset basis) or factor names (factor basis).
    pub assets: &'a [&'a str],
    /// Simple return shocks, aligned with `assets`.
    pub shocks: &'a [f64],
}

impl<'a> ScenarioSpec<'a> {
    /// Number of shocks in the scenario.
    #[must_use]
    pub fn len(&self) -> usize {
        self.shocks.len()
    }

    /// Whether the scenario carries no shocks.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.shocks.is_empty()
    }

    /// Index of `item` in the scenario's `assets`, if present.
    #[must_use]
    pub fn index_of(&self, item: &str) -> Option<usize> {
        self.assets.iter().position(|&a| a == item)
    }
}

/// Severity class of the replayed portfolio shock.
///
/// The loss is `-portfolio_shock`. Each boundary belongs to the more
/// severe class: a loss of exactly 5% is [`DrawdownClass::Moderate`],
/// exactly 15% is [`DrawdownClass::Severe`], exactly 30% is
/// [`DrawdownClass::Extreme`]. A non-finite shock is not meaningful
/// (replay rejects it); [`DrawdownClass::classify`] maps NaN to
/// `Extreme` conservatively.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DrawdownClass {
    /// `shock >= 0`: no loss.
    NoLoss,
    /// `0 < loss < 5%`.
    Mild,
    /// `5% <= loss < 15%`.
    Moderate,
    /// `15% <= loss < 30%`.
    Severe,
    /// `loss >= 30%`.
    Extreme,
}

impl DrawdownClass {
    /// Classify a portfolio shock (a simple return; negative is a loss).
    #[must_use]
    pub fn classify(shock: f64) -> Self {
        let loss = -shock;
        if loss <= 0.0 {
            Self::NoLoss
        } else if loss < MILD_LOSS {
            Self::Mild
        } else if loss < MODERATE_LOSS {
            Self::Moderate
        } else if loss < SEVERE_LOSS {
            Self::Severe
        } else {
            Self::Extreme
        }
    }

    /// Stable lowercase name (`no-loss`, `mild`, `moderate`, `severe`,
    /// `extreme`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NoLoss => "no-loss",
            Self::Mild => "mild",
            Self::Moderate => "moderate",
            Self::Severe => "severe",
            Self::Extreme => "extreme",
        }
    }
}

/// Portfolio shock and its per-item decomposition.
#[derive(Debug, Clone, PartialEq)]
pub struct StressResult {
    /// `sum_i w_i * shock_i`, the portfolio simple return over the
    /// scenario window.
    pub portfolio_shock: f64,
    /// Per-item contributions `w_i * shock_i`, same order as the
    /// inputs (assets for asset-basis scenarios, factors for
    /// factor-basis scenarios). They sum to `portfolio_shock`.
    pub per_asset_contribution: Vec<f64>,
    /// Index (into the weights / scenario `assets`) of the most negative
    /// contribution; `None` for an empty portfolio. Ties go to the
    /// lowest index.
    pub worst_asset: Option<usize>,
    /// Severity class of `portfolio_shock`.
    pub drawdown_class: DrawdownClass,
}

/// Stress error variants.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StressError {
    /// Weights and shocks differ in length.
    LengthMismatch,
    /// A weight or shock is NaN or infinite (NS-23: rejected at the
    /// boundary).
    NonFinite,
    /// A named holding is not covered by the scenario.
    UnknownAsset,
    /// The scenario's `assets` and `shocks` are not aligned.
    ScenarioMismatch,
}

impl core::fmt::Display for StressError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::LengthMismatch => write!(f, "weights and shocks must be equal length"),
            Self::NonFinite => write!(f, "weights and shocks must be finite"),
            Self::UnknownAsset => write!(f, "holding is not covered by the scenario"),
            Self::ScenarioMismatch => write!(f, "scenario assets and shocks must be aligned"),
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for StressError {}

/// Replay a raw shock vector against aligned weights.
///
/// `weights` are return-space exposures and `shocks` simple returns;
/// both must be finite and the same length. The result is the linear
/// decomposition `contribution_i = w_i * shock_i` with
/// `portfolio_shock = sum_i contribution_i`.
///
/// # Errors
/// [`StressError::LengthMismatch`] when the slices differ in length;
/// [`StressError::NonFinite`] when any weight or shock is NaN or
/// infinite.
pub fn replay_shocks(weights: &[f64], shocks: &[f64]) -> Result<StressResult, StressError> {
    if weights.len() != shocks.len() {
        return Err(StressError::LengthMismatch);
    }
    if weights.iter().chain(shocks).any(|v| !v.is_finite()) {
        return Err(StressError::NonFinite);
    }
    let per_asset_contribution: Vec<f64> =
        weights.iter().zip(shocks).map(|(&w, &s)| w * s).collect();
    let portfolio_shock: f64 = per_asset_contribution.iter().sum();
    let worst_asset = if per_asset_contribution.is_empty() {
        None
    } else {
        let mut worst = 0;
        for (i, c) in per_asset_contribution.iter().enumerate() {
            if *c < per_asset_contribution[worst] {
                worst = i;
            }
        }
        Some(worst)
    };
    Ok(StressResult {
        portfolio_shock,
        per_asset_contribution,
        worst_asset,
        drawdown_class: DrawdownClass::classify(portfolio_shock),
    })
}

/// Replay a scenario against portfolio weights aligned with
/// `scenario.assets`.
///
/// See [`replay_shocks`] for the numeric contract and the module docs
/// for the shock application policy.
///
/// # Errors
/// [`StressError::LengthMismatch`] when `weights.len() !=
/// scenario.len()`; [`StressError::NonFinite`] when any weight is NaN
/// or infinite.
pub fn replay(weights: &[f64], scenario: &ScenarioSpec<'_>) -> Result<StressResult, StressError> {
    replay_shocks(weights, scenario.shocks)
}

/// Replay a scenario against named holdings, aggregating repeated
/// names and zero-filling assets the portfolio does not hold.
///
/// The result is invariant to the order of `holdings` and does not
/// depend on how many times a name appears (repeated entries sum).
///
/// # Errors
/// [`StressError::UnknownAsset`] when a holding is not covered by the
/// scenario; [`StressError::NonFinite`] when a weight is NaN or
/// infinite; [`StressError::ScenarioMismatch`] when the scenario's
/// `assets` and `shocks` are not aligned.
pub fn replay_named(
    holdings: &[(&str, f64)],
    scenario: &ScenarioSpec<'_>,
) -> Result<StressResult, StressError> {
    if scenario.assets.len() != scenario.shocks.len() {
        return Err(StressError::ScenarioMismatch);
    }
    let mut weights = alloc::vec![0.0; scenario.len()];
    for &(name, weight) in holdings {
        if !weight.is_finite() {
            return Err(StressError::NonFinite);
        }
        let index = scenario.index_of(name).ok_or(StressError::UnknownAsset)?;
        weights[index] += weight;
    }
    replay_shocks(&weights, scenario.shocks)
}

// ---------------------------------------------------------------------
// Scenario data.
//
// Every table is aligned with its asset list and documented in the
// module header. Rounded magnitudes are deliberate: see `source`.
// ---------------------------------------------------------------------

/// Asset order shared by the seven-asset historical scenarios.
const HISTORICAL_ASSETS: [&str; 7] = ["SPY", "QQQ", "AGG", "TLT", "GLD", "EFA", "HYG"];

/// Factor order shared by the factor-basis scenarios (Fama-French).
const FACTOR_ASSETS: [&str; 3] = ["Mkt-RF", "SMB", "HML"];

const GFC_2008_SHOCKS: [f64; 7] = [-0.55, -0.54, 0.04, 0.25, 0.20, -0.60, -0.30];
const COVID_2020_SHOCKS: [f64; 7] = [-0.34, -0.28, -0.04, 0.15, -0.03, -0.32, -0.18];
// Close-to-close price returns, /fast/quant-data tapes, 2022-01-03..2022-10-12.
const RATES_2022_SHOCKS: [f64; 7] = [
    -0.25360574,
    -0.34609637,
    -0.15728155,
    -0.30457383,
    -0.07330836,
    -0.29650212,
    -0.17695756,
];

// Cumulative Fama-French daily factors over each window, rounded to 1e-6.
const GFC_2008_FACTOR_SHOCKS: [f64; 3] = [-0.554191, -0.041178, -0.224758];
const COVID_2020_FACTOR_SHOCKS: [f64; 3] = [-0.339560, -0.025540, -0.179239];
const RATES_2022_FACTOR_SHOCKS: [f64; 3] = [-0.252666, -0.022246, 0.217973];

const GFC_WINDOW: &str = "2007-10-09..2009-03-09";
const COVID_WINDOW: &str = "2020-02-19..2020-03-23";
const RATES_WINDOW: &str = "2022-01-03..2022-10-12";

const GFC_APPROX_SOURCE: &str = "approximate peak-to-trough total returns, rounded from commonly \
published index drawdowns (S&P 500 about -55%, Nasdaq-100 about -54%, MSCI EAFE about -60%, US \
Aggregate about +4%, long Treasuries about +25%, gold about +20%, US high yield about -30%); not \
an exact historical series";
const COVID_APPROX_SOURCE: &str =
    "approximate peak-to-trough total returns, rounded from commonly \
published index drawdowns (S&P 500 -33.9%, Nasdaq-100 about -28%, MSCI EAFE about -32%, US \
Aggregate about -4% on liquidity stress, long Treasuries about +15%, gold about -3%, US high \
yield about -18%); not an exact historical series";
const RATES_TAPE_SOURCE: &str = "close-to-close price returns derived from /fast/quant-data tapes \
(quant.tape.v1, daily, price_scale 1e8), window 2022-01-03..2022-10-12 (SPY's 2022 max drawdown); \
dividends not included; rounded to 1e-8";
const FACTOR_SOURCE: &str = "cumulative Fama-French daily factors from /fast/quant-data/factors/\
ff-daily.json (values in basis points), compounded over the window and rounded to 1e-6";

/// 2008 Global Financial Crisis, per-asset (approximate, window
/// 2007-10-09..2009-03-09).
#[must_use]
pub fn gfc_2008() -> ScenarioSpec<'static> {
    ScenarioSpec {
        name: "gfc-2008",
        window: GFC_WINDOW,
        source: GFC_APPROX_SOURCE,
        basis: ShockBasis::Asset,
        provenance: Provenance::Approximate,
        assets: &HISTORICAL_ASSETS,
        shocks: &GFC_2008_SHOCKS,
    }
}

/// 2008 Global Financial Crisis, factor basis (real Fama-French data
/// over 2007-10-09..2009-03-09; weights are factor loadings).
#[must_use]
pub fn gfc_2008_factor() -> ScenarioSpec<'static> {
    ScenarioSpec {
        name: "gfc-2008-factor",
        window: GFC_WINDOW,
        source: FACTOR_SOURCE,
        basis: ShockBasis::Factor,
        provenance: Provenance::Tape,
        assets: &FACTOR_ASSETS,
        shocks: &GFC_2008_FACTOR_SHOCKS,
    }
}

/// COVID-2020 crash, per-asset (approximate, window
/// 2020-02-19..2020-03-23).
#[must_use]
pub fn covid_2020() -> ScenarioSpec<'static> {
    ScenarioSpec {
        name: "covid-2020",
        window: COVID_WINDOW,
        source: COVID_APPROX_SOURCE,
        basis: ShockBasis::Asset,
        provenance: Provenance::Approximate,
        assets: &HISTORICAL_ASSETS,
        shocks: &COVID_2020_SHOCKS,
    }
}

/// COVID-2020 crash, factor basis (real Fama-French data over
/// 2020-02-19..2020-03-23; weights are factor loadings).
#[must_use]
pub fn covid_2020_factor() -> ScenarioSpec<'static> {
    ScenarioSpec {
        name: "covid-2020-factor",
        window: COVID_WINDOW,
        source: FACTOR_SOURCE,
        basis: ShockBasis::Factor,
        provenance: Provenance::Tape,
        assets: &FACTOR_ASSETS,
        shocks: &COVID_2020_FACTOR_SHOCKS,
    }
}

/// 2022 rates drawdown, per-asset (derived from the market tapes,
/// window 2022-01-03..2022-10-12).
#[must_use]
pub fn rates_2022() -> ScenarioSpec<'static> {
    ScenarioSpec {
        name: "rates-2022",
        window: RATES_WINDOW,
        source: RATES_TAPE_SOURCE,
        basis: ShockBasis::Asset,
        provenance: Provenance::Tape,
        assets: &HISTORICAL_ASSETS,
        shocks: &RATES_2022_SHOCKS,
    }
}

/// 2022 rates drawdown, factor basis (real Fama-French data over
/// 2022-01-03..2022-10-12; weights are factor loadings).
#[must_use]
pub fn rates_2022_factor() -> ScenarioSpec<'static> {
    ScenarioSpec {
        name: "rates-2022-factor",
        window: RATES_WINDOW,
        source: FACTOR_SOURCE,
        basis: ShockBasis::Factor,
        provenance: Provenance::Tape,
        assets: &FACTOR_ASSETS,
        shocks: &RATES_2022_FACTOR_SHOCKS,
    }
}
