//! Research study pipeline (WS-G): one deterministic computation over an
//! aligned daily price panel, serialized as a canonical result object.
//!
//! A study in the quant program is Dataset + Article: the dataset is the
//! input panel (identified by SHA-256 in the manifest, outside this
//! module), the article is the rendered report. This module owns the
//! numbers between them, so the study runner and the reproducibility test
//! execute the same code path.
//!
//! ## Determinism contract
//!
//! - Symbols are processed in the caller's order, which the manifest
//!   fixes as lexicographic; dates ascend.
//! - Every sum runs in that order in a single thread: no hash maps, no
//!   sampling, no randomness. There are no seeds because there is no
//!   stochastic step; equal inputs give bit-equal `f64` outputs on any
//!   IEEE-754 platform.
//! - HHI weights are `|return|` shares rounded to exactly 10,000 bp by
//!   largest remainder, ties broken by symbol order.
//! - Percentiles are the linear interpolation of the ascending order
//!   statistics at rank `p * (n - 1)` (the numpy default `linear`
//!   method, the same convention as [`crate::tail::historical_var`]).
//! - Results are compared with the combined tolerance of
//!   [`STUDY_ATOL`] / [`STUDY_RTOL`] ([`compare`]), never by exact `f64`
//!   equality (NS-19); integer counts and dates are exact.

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use serde_json::{json, Map, Value};

use crate::factor_regression::{regress, RegressionRow};

/// Absolute component of the study comparison tolerance (NS-20).
pub const STUDY_ATOL: f64 = 1e-12;

/// Relative component of the study comparison tolerance (NS-21).
pub const STUDY_RTOL: f64 = 1e-12;

/// Trading days per year used to annualise the portfolio volatility.
pub const TRADING_DAYS_PER_YEAR: f64 = 252.0;

/// One daily factor observation in decimal returns, keyed by `YYYYMMDD`.
///
/// The caller joins the Fama-French daily factors to the panel dates;
/// the first observation for a date wins when a date repeats.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FactorObservation {
    /// `YYYYMMDD` date key.
    pub date: i64,
    /// Market excess return (Mkt-RF), decimal.
    pub mkt_rf: f64,
    /// Size factor (SMB), decimal.
    pub smb: f64,
    /// Value factor (HML), decimal.
    pub hml: f64,
    /// Risk-free rate, decimal.
    pub rf: f64,
}

/// An aligned daily price panel: one close series per symbol over the
/// same ascending date grid.
#[derive(Debug, Clone, Copy)]
pub struct Panel<'a> {
    /// Symbols in the fixed order (the manifest fixes lexicographic).
    pub symbols: &'a [String],
    /// Close series, one per symbol, each `dates.len()` long.
    pub closes: &'a [Vec<f64>],
    /// `YYYYMMDD` date keys, ascending, one per close.
    pub dates: &'a [i64],
    /// Index of the benchmark symbol in `symbols`.
    pub benchmark: usize,
}

/// Tuning knobs of the study computation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StudyConfig {
    /// Rolling beta / tracking-error window in trading days.
    pub rolling_window: usize,
    /// Historical VaR confidence levels (loss quantiles).
    pub var_confidences: [f64; 2],
    /// How many of the deepest ETF drawdowns the result lists.
    pub worst_drawdowns: usize,
}

impl Default for StudyConfig {
    fn default() -> Self {
        Self {
            rolling_window: 63,
            var_confidences: [0.95, 0.99],
            worst_drawdowns: 5,
        }
    }
}

/// Study computation failures.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StudyError {
    /// Fewer than two dates: no return can be formed.
    InsufficientObservations,
    /// A close series length differs from the date grid (or no series).
    MisalignedPanel,
    /// The benchmark index is outside `symbols`.
    BenchmarkOutOfRange,
    /// A constructed HHI weight vector was rejected by the math core.
    Weights,
}

impl core::fmt::Display for StudyError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InsufficientObservations => write!(f, "need at least two dates"),
            Self::MisalignedPanel => write!(f, "close series must match the date grid"),
            Self::BenchmarkOutOfRange => write!(f, "benchmark index out of range"),
            Self::Weights => write!(f, "HHI weights rejected by the math core"),
        }
    }
}

impl std::error::Error for StudyError {}

/// `YYYYMMDD` calendar date (UTC) of a unix-millisecond timestamp.
///
/// The inverse of Howard Hinnant's days-from-civil algorithm, integer
/// only: `days = div_euclid(ms, 86_400_000)` then the civil-from-days
/// decomposition. Used to key daily bars and factor rows; it never
/// consults a local timezone or a clock.
#[must_use]
pub fn civil_date(unix_ms: i64) -> i64 {
    let z = unix_ms.div_euclid(86_400_000) + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097; // [0, 146096]
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365; // [0, 399]
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); // [0, 365]
    let mp = (5 * doy + 2) / 153; // [0, 11]
    let d = doy - (153 * mp + 2) / 5 + 1; // [1, 31]
    let m = if mp < 10 { mp + 3 } else { mp - 9 }; // [1, 12]
    let y = if m <= 2 { y + 1 } else { y };
    y * 10_000 + m * 100 + d
}

/// The simple return between two consecutive closes; a non-positive
/// previous close carries no ratio information and yields `0.0` (L-1).
fn pair_return(pair: &[f64]) -> f64 {
    match pair {
        [prev, cur] if *prev > 0.0 => cur / prev - 1.0,
        _ => 0.0,
    }
}

fn mean(xs: &[f64]) -> f64 {
    if xs.is_empty() {
        return 0.0;
    }
    let mut sum = 0.0;
    for &x in xs {
        sum += x;
    }
    sum / xs.len() as f64
}

/// Sample standard deviation (`n - 1` denominator); 0 for fewer than two
/// observations.
fn sample_std(xs: &[f64]) -> f64 {
    if xs.len() < 2 {
        return 0.0;
    }
    let m = mean(xs);
    let mut ss = 0.0;
    for &x in xs {
        let d = x - m;
        ss += d * d;
    }
    crate::fm::sqrt(ss / (xs.len() - 1) as f64)
}

/// Linear-interpolation percentile over ascending order statistics at
/// rank `p * (n - 1)`. `None` for an empty sample.
fn quantile_sorted(sorted: &[f64], p: f64) -> Option<f64> {
    let max_rank = (sorted.len().checked_sub(1))? as f64;
    let rank = (p * max_rank).clamp(0.0, max_rank);
    let index = rank as usize;
    let frac = rank - index as f64;
    let lo = *sorted.get(index)?;
    let value = match sorted.get(index + 1) {
        Some(next) => lo + frac * (next - lo),
        None => lo,
    };
    Some(value)
}

/// Pearson correlation; `None` when lengths differ, the sample is too
/// short, or either side has zero variance.
fn pearson(x: &[f64], y: &[f64]) -> Option<f64> {
    if x.len() != y.len() || x.len() < 2 {
        return None;
    }
    let mx = mean(x);
    let my = mean(y);
    let mut cov = 0.0;
    let mut vx = 0.0;
    let mut vy = 0.0;
    for (&a, &b) in x.iter().zip(y) {
        let da = a - mx;
        let db = b - my;
        cov += da * db;
        vx += da * da;
        vy += db * db;
    }
    if vx <= 0.0 || vy <= 0.0 {
        return None;
    }
    Some(cov / crate::fm::sqrt(vx * vy))
}

/// `|return|` shares rounded to exactly 10,000 bp by largest remainder
/// (ties by symbol order). A zero-dispersion day carries the uniform
/// share: no name moved, so every name has the same weight.
fn hhi_weights_bp(returns: &[f64]) -> Result<Vec<i64>, StudyError> {
    let n = returns.len();
    if n == 0 {
        return Err(StudyError::InsufficientObservations);
    }
    let mut abs = Vec::with_capacity(n);
    let mut total = 0.0;
    for &r in returns {
        let a = r.abs();
        abs.push(a);
        total += a;
    }
    let uniform = 1.0 / n as f64;
    let mut floors = Vec::with_capacity(n);
    let mut fracs = Vec::with_capacity(n);
    let mut assigned = 0i64;
    for &a in &abs {
        let raw = if total > 0.0 { a / total } else { uniform } * 10_000.0;
        let floor = raw.floor();
        #[allow(clippy::cast_possible_truncation)] // floor >= 0 and <= 10,000
        let floor = floor as i64;
        floors.push(floor);
        fracs.push(raw - floor as f64);
        assigned += floor;
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| fracs[j].total_cmp(&fracs[i]).then(i.cmp(&j)));
    let deficit = (10_000 - assigned).clamp(0, n as i64);
    for &i in order.iter().take(deficit as usize) {
        floors[i] += 1;
    }
    Ok(floors)
}

/// Summary of a numeric series as a canonical JSON object.
fn summary(values: &[f64]) -> Value {
    if values.is_empty() {
        return json!({"max": null, "median": null, "min": null, "p10": null, "p90": null});
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let pick = |p: f64| quantile_sorted(&sorted, p).map_or(Value::Null, Value::from);
    json!({
        "max": sorted.last().copied().map_or(Value::Null, Value::from),
        "median": pick(0.5),
        "min": sorted.first().copied().map_or(Value::Null, Value::from),
        "p10": pick(0.10),
        "p90": pick(0.90),
    })
}

/// Compute the study results over `panel`.
///
/// The output is a canonical JSON object (sorted keys at every depth)
/// with the `universe`, `portfolio`, `drawdowns`, `concentration`,
/// `rolling_beta`, `tail`, and `factor` sections documented in the study
/// article. `factor` is `null` when fewer than four factor-aligned rows
/// exist or the design matrix is singular.
///
/// # Errors
/// [`StudyError`] on an empty or misaligned panel, an out-of-range
/// benchmark, or a rejected HHI weight vector.
pub fn compute(
    panel: &Panel<'_>,
    factors: &[FactorObservation],
    config: &StudyConfig,
) -> Result<Value, StudyError> {
    let days = panel.dates.len();
    if days < 2 {
        return Err(StudyError::InsufficientObservations);
    }
    let n = panel.symbols.len();
    if n == 0 || panel.closes.len() != n {
        return Err(StudyError::MisalignedPanel);
    }
    if panel.closes.iter().any(|series| series.len() != days) {
        return Err(StudyError::MisalignedPanel);
    }
    let benchmark = panel
        .closes
        .get(panel.benchmark)
        .ok_or(StudyError::BenchmarkOutOfRange)?;
    let benchmark_symbol = panel
        .symbols
        .get(panel.benchmark)
        .ok_or(StudyError::BenchmarkOutOfRange)?;

    // Time-major simple returns: rows[t] holds every symbol's return on
    // return day t (date index t + 1), symbols in panel order.
    let return_days = days - 1;
    let mut rows: Vec<Vec<f64>> = (0..return_days).map(|_| Vec::with_capacity(n)).collect();
    for series in panel.closes {
        for (row, pair) in rows.iter_mut().zip(series.windows(2)) {
            row.push(pair_return(pair));
        }
    }
    let benchmark_returns: Vec<f64> = benchmark.windows(2).map(pair_return).collect();

    // Equal-weight universe portfolio: arithmetic mean return per day,
    // compounded into an equity curve anchored at 1.0.
    let ew_returns: Vec<f64> = rows.iter().map(|row| mean(row)).collect();
    let mut equity = Vec::with_capacity(days);
    equity.push(1.0);
    for &r in &ew_returns {
        let next = equity.last().copied().unwrap_or(1.0) * (1.0 + r);
        equity.push(next);
    }
    let portfolio_dd = crate::drawdown::analyze(&equity);
    let final_equity = equity.last().copied().unwrap_or(1.0);
    let underwater_at_end = portfolio_dd
        .underwater
        .last()
        .map_or(0.0, |point| point.fraction);

    // Per-ETF drawdown anatomy over the same window.
    let mut etf_drawdowns: Vec<(String, f64, i64, Option<i64>)> = Vec::with_capacity(n);
    for (symbol, series) in panel.symbols.iter().zip(panel.closes) {
        let dd = crate::drawdown::analyze(series);
        let trough_date = panel.dates.get(dd.trough_index).copied().unwrap_or(0);
        let recovery_date = dd.recovery_index.and_then(|i| panel.dates.get(i).copied());
        etf_drawdowns.push((symbol.clone(), dd.max_drawdown, trough_date, recovery_date));
    }
    etf_drawdowns.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
    let drawdown_values: Vec<f64> = etf_drawdowns.iter().map(|entry| entry.1).collect();
    let recovered = etf_drawdowns
        .iter()
        .filter(|entry| entry.3.is_some())
        .count();
    let still_underwater = n - recovered;
    let worst: Vec<Value> = etf_drawdowns
        .iter()
        .take(config.worst_drawdowns)
        .map(|(symbol, dd, trough, recovery)| {
            json!({
                "max_drawdown": dd,
                "recovery_date": recovery.map_or(Value::Null, Value::from),
                "symbol": symbol,
                "trough_date": trough,
            })
        })
        .collect();

    // Cross-sectional concentration: how much of the day's absolute move
    // sits in how few names (HHI in bp-squared, effective N = 1e8 / HHI).
    struct DayExtreme {
        hhi: i64,
        day: usize,
        symbol: usize,
        weight: i64,
    }
    let mut hhi_series = Vec::with_capacity(return_days);
    let mut extremes: Vec<DayExtreme> = Vec::with_capacity(return_days);
    for (t, row) in rows.iter().enumerate() {
        let weights = hhi_weights_bp(row)?;
        let hhi = crate::concentration::hhi(&weights).map_err(|_| StudyError::Weights)?;
        hhi_series.push(hhi);
        let top = weights
            .iter()
            .enumerate()
            .max_by(|(i, a), (j, b)| a.cmp(b).then(j.cmp(i)))
            .map_or((0, 0), |(index, &weight)| (index, weight));
        extremes.push(DayExtreme {
            hhi,
            day: t,
            symbol: top.0,
            weight: top.1,
        });
    }
    let extreme_day = |pick: fn(i64, i64) -> bool| -> Value {
        let mut chosen: Option<&DayExtreme> = None;
        for entry in &extremes {
            let better = match chosen {
                None => true,
                Some(current) => pick(entry.hhi, current.hhi),
            };
            if better {
                chosen = Some(entry);
            }
        }
        match chosen {
            Some(entry) => json!({
                "date": panel.dates.get(entry.day + 1).copied().map_or(Value::Null, Value::from),
                "hhi_bp": entry.hhi,
                "top_share_pct": Value::from(entry.weight as f64 / 100.0),
                "top_symbol": panel.symbols.get(entry.symbol).map_or(Value::Null, |s| Value::from(s.as_str())),
            }),
            None => Value::Null,
        }
    };
    let hhi_values: Vec<f64> = hhi_series.iter().map(|&h| h as f64).collect();
    let effective_n: Vec<f64> = hhi_series
        .iter()
        .map(|&h| 100_000_000.0 / h as f64)
        .collect();
    let mut bands = alloc::collections::BTreeMap::new();
    for band in [
        crate::widget::DOJ_UNCONCENTRATED,
        crate::widget::DOJ_MODERATELY_CONCENTRATED,
        crate::widget::DOJ_HIGHLY_CONCENTRATED,
    ] {
        bands.insert(band, 0u64);
    }
    for &hhi in &hhi_series {
        if let Some(count) = bands.get_mut(crate::widget::doj_threshold_band(hhi)) {
            *count += 1;
        }
    }
    let bands: Map<String, Value> = bands
        .into_iter()
        .map(|(band, count)| (band.to_string(), Value::from(count)))
        .collect();
    let abs_portfolio: Vec<f64> = ew_returns.iter().map(|r| r.abs()).collect();
    let underwater_series: Vec<f64> = portfolio_dd
        .underwater
        .iter()
        .skip(1)
        .map(|point| point.fraction)
        .collect();
    let corr_abs = pearson(&hhi_values, &abs_portfolio).map_or(Value::Null, Value::from);
    let corr_underwater = pearson(&hhi_values, &underwater_series).map_or(Value::Null, Value::from);

    // Rolling market beta of the equal-weight universe against the
    // benchmark, plus its tracking error.
    let betas =
        crate::rolling::rolling_beta(&ew_returns, &benchmark_returns, config.rolling_window);
    let tracking = crate::rolling::rolling_tracking_error(
        &ew_returns,
        &benchmark_returns,
        config.rolling_window,
    );
    let mut sorted_betas = betas.clone();
    sorted_betas.sort_by(f64::total_cmp);
    let above_one = betas.iter().filter(|b| **b > 1.0).count();
    let rolling = json!({
        "last": betas.last().copied().map_or(Value::Null, Value::from),
        "max": sorted_betas.last().copied().map_or(Value::Null, Value::from),
        "median": quantile_sorted(&sorted_betas, 0.5).map_or(Value::Null, Value::from),
        "min": sorted_betas.first().copied().map_or(Value::Null, Value::from),
        "share_above_one": if betas.is_empty() { Value::Null } else { Value::from(above_one as f64 / betas.len() as f64) },
        "tracking_error_max": tracking.iter().copied().reduce(f64::max).map_or(Value::Null, Value::from),
        "window": config.rolling_window,
        "windows": betas.len(),
    });

    // Tail risk of the equal-weight portfolio.
    let [conf_a, conf_b] = config.var_confidences;
    let var_a = crate::tail::historical_var(&ew_returns, conf_a)
        .map_err(|_| StudyError::InsufficientObservations)?;
    let var_b = crate::tail::historical_var(&ew_returns, conf_b)
        .map_err(|_| StudyError::InsufficientObservations)?;
    let (skew, kurtosis) = crate::tail::sample_skew_kurtosis(&ew_returns);
    #[allow(clippy::cast_possible_truncation)] // 0.95 -> "var_p95"
    let key_a = format!("var_p{}", (conf_a * 100.0).round() as i64);
    #[allow(clippy::cast_possible_truncation)]
    let key_b = format!("var_p{}", (conf_b * 100.0).round() as i64);
    let mut tail = Map::new();
    tail.insert(key_a, Value::from(var_a));
    tail.insert(key_b, Value::from(var_b));
    tail.insert("kurtosis".to_string(), Value::from(kurtosis));
    tail.insert("skew".to_string(), Value::from(skew));

    // Fama-French 3-factor regression of the universe portfolio: how much
    // of the move is market beta and style tilts.
    let mut by_date = alloc::collections::BTreeMap::new();
    for observation in factors {
        by_date.entry(observation.date).or_insert(observation);
    }
    let mut regression_rows = Vec::new();
    for (t, row) in rows.iter().enumerate() {
        let date = panel.dates.get(t + 1).copied().unwrap_or(0);
        if let Some(observation) = by_date.get(&date) {
            regression_rows.push(RegressionRow {
                date,
                y: mean(row) - observation.rf,
                mkt: benchmark_returns.get(t).copied().unwrap_or(0.0) - observation.rf,
                smb: observation.smb,
                hml: observation.hml,
            });
        }
    }
    let factor = match regress(&regression_rows) {
        Ok(ols) => {
            let [alpha, beta_mkt, beta_smb, beta_hml] = ols.beta;
            let [t_alpha, t_mkt, t_smb, t_hml] = ols.tstats;
            json!({
                "alpha": alpha,
                "beta_hml": beta_hml,
                "beta_mkt": beta_mkt,
                "beta_smb": beta_smb,
                "n": ols.n,
                "r2": ols.r2,
                "t_alpha": t_alpha,
                "t_hml": t_hml,
                "t_mkt": t_mkt,
                "t_smb": t_smb,
            })
        }
        Err(_) => Value::Null,
    };

    let mut drawdowns = Map::new();
    drawdowns.insert("count".to_string(), Value::from(n));
    drawdowns.insert("recovered".to_string(), Value::from(recovered));
    drawdowns.insert("unrecovered".to_string(), Value::from(still_underwater));
    if let Value::Object(stats) = summary(&drawdown_values) {
        for (key, value) in stats {
            drawdowns.insert(key, value);
        }
    }
    drawdowns.insert("worst".to_string(), Value::Array(worst));

    let mut concentration = Map::new();
    concentration.insert("hhi_bp".to_string(), summary(&hhi_values));
    concentration.insert("effective_n".to_string(), summary(&effective_n));
    concentration.insert("hhi_max_day".to_string(), extreme_day(|a, b| a > b));
    concentration.insert("hhi_min_day".to_string(), extreme_day(|a, b| a < b));
    concentration.insert("bands".to_string(), Value::Object(bands));
    concentration.insert("corr_abs_portfolio_return".to_string(), corr_abs);
    concentration.insert("corr_underwater".to_string(), corr_underwater);

    let mut portfolio = Map::new();
    portfolio.insert(
        "max_drawdown".to_string(),
        Value::from(portfolio_dd.max_drawdown),
    );
    portfolio.insert(
        "trough_date".to_string(),
        panel
            .dates
            .get(portfolio_dd.trough_index)
            .copied()
            .map_or(Value::Null, Value::from),
    );
    portfolio.insert(
        "recovery_date".to_string(),
        portfolio_dd
            .recovery_index
            .and_then(|i| panel.dates.get(i).copied())
            .map_or(Value::Null, Value::from),
    );
    portfolio.insert(
        "underwater_at_end".to_string(),
        Value::from(underwater_at_end),
    );
    portfolio.insert("total_return".to_string(), Value::from(final_equity - 1.0));
    portfolio.insert(
        "annualized_vol".to_string(),
        Value::from(sample_std(&ew_returns) * crate::fm::sqrt(TRADING_DAYS_PER_YEAR)),
    );
    portfolio.insert("final_equity".to_string(), Value::from(final_equity));

    let universe = json!({
        "benchmark": benchmark_symbol,
        "days": days,
        "end_date": panel.dates.last().copied().map_or(Value::Null, Value::from),
        "return_days": return_days,
        "start_date": panel.dates.first().copied().map_or(Value::Null, Value::from),
        "symbols": n,
        "trading_days_per_year": TRADING_DAYS_PER_YEAR,
    });

    let mut results = Map::new();
    results.insert("universe".to_string(), universe);
    results.insert("portfolio".to_string(), Value::Object(portfolio));
    results.insert("drawdowns".to_string(), Value::Object(drawdowns));
    results.insert("concentration".to_string(), Value::Object(concentration));
    results.insert("rolling_beta".to_string(), rolling);
    results.insert("tail".to_string(), Value::Object(tail));
    results.insert("factor".to_string(), factor);
    Ok(crate::widget::canonical(&Value::Object(results)))
}

/// Compare two study result trees under the documented tolerance.
///
/// Integers, strings, booleans and nulls must match exactly; numbers
/// compare with `|actual - expected| <= STUDY_ATOL + STUDY_RTOL *
/// |expected|` (NS-20/21). Returns a path-qualified description of the
/// first mismatch.
///
/// # Errors
/// The first mismatching path, as a human-readable string.
pub fn compare(actual: &Value, expected: &Value) -> Result<(), String> {
    compare_at("$", actual, expected)
}

fn compare_at(path: &str, actual: &Value, expected: &Value) -> Result<(), String> {
    match (actual, expected) {
        (Value::Number(a), Value::Number(b)) => {
            if let (Some(ai), Some(bi)) = (a.as_i64(), b.as_i64()) {
                if ai == bi {
                    return Ok(());
                }
                return Err(format!("{path}: {ai} != {bi}"));
            }
            let af = a.as_f64().unwrap_or(f64::NAN);
            let bf = b.as_f64().unwrap_or(f64::NAN);
            if (af - bf).abs() <= STUDY_ATOL + STUDY_RTOL * bf.abs() {
                Ok(())
            } else {
                Err(format!("{path}: {af} != {bf}"))
            }
        }
        (Value::Object(a), Value::Object(b)) => {
            if a.len() != b.len() {
                return Err(format!("{path}: {} keys != {} keys", a.len(), b.len()));
            }
            for (key, value) in a {
                let other = b
                    .get(key)
                    .ok_or_else(|| format!("{path}.{key}: missing on the expected side"))?;
                compare_at(&format!("{path}.{key}"), value, other)?;
            }
            Ok(())
        }
        (Value::Array(a), Value::Array(b)) => {
            if a.len() != b.len() {
                return Err(format!("{path}: {} items != {} items", a.len(), b.len()));
            }
            for (i, (value, other)) in a.iter().zip(b).enumerate() {
                compare_at(&format!("{path}[{i}]"), value, other)?;
            }
            Ok(())
        }
        _ => {
            if actual == expected {
                Ok(())
            } else {
                Err(format!("{path}: {actual} != {expected}"))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn panel<'a>(symbols: &'a [String], closes: &'a [Vec<f64>], dates: &'a [i64]) -> Panel<'a> {
        Panel {
            symbols,
            closes,
            dates,
            benchmark: 0,
        }
    }

    #[test]
    fn civil_date_matches_known_dates() {
        assert_eq!(civil_date(1_639_146_600_000), 20211210);
        assert_eq!(civil_date(0), 19700101);
        assert_eq!(civil_date(1_796_826_600_000), 20261209);
        assert_eq!(civil_date(-1), 19691231);
    }

    #[test]
    fn hhi_weights_sum_to_10000_and_round_by_largest_remainder() {
        let weights = hhi_weights_bp(&[1.0, 2.0, 3.0]).expect("weights");
        assert_eq!(weights, vec![1667, 3333, 5000]);
        assert_eq!(weights.iter().sum::<i64>(), 10_000);
    }

    #[test]
    fn zero_dispersion_day_carries_the_uniform_share() {
        let weights = hhi_weights_bp(&[0.0, 0.0, 0.0, 0.0]).expect("weights");
        assert_eq!(weights, vec![2500, 2500, 2500, 2500]);
        let hhi = crate::concentration::hhi(&weights).expect("hhi");
        assert_eq!(hhi, 25_000_000);
    }

    #[test]
    fn quantile_interpolates_order_statistics() {
        let sorted = [0.0, 10.0];
        assert_eq!(quantile_sorted(&sorted, 0.5), Some(5.0));
        assert_eq!(quantile_sorted(&sorted, 0.0), Some(0.0));
        assert_eq!(quantile_sorted(&sorted, 1.0), Some(10.0));
        assert_eq!(quantile_sorted(&[], 0.5), None);
    }

    #[test]
    fn pearson_guards_zero_variance() {
        assert_eq!(pearson(&[1.0, 1.0, 1.0], &[1.0, 2.0, 3.0]), None);
        let perfect = pearson(&[1.0, 2.0, 3.0], &[2.0, 4.0, 6.0]).expect("variance");
        assert!((perfect - 1.0).abs() < 1e-15);
    }

    #[test]
    fn compute_is_deterministic_and_reports_the_known_drawdown() {
        let symbols = vec!["AAA".to_string(), "BBB".to_string()];
        let closes = vec![
            vec![100.0, 110.0, 99.0, 110.0, 120.0],
            vec![50.0, 55.0, 52.5, 60.0, 66.0],
        ];
        let dates = vec![20240102, 20240103, 20240104, 20240105, 20240108];
        let p = panel(&symbols, &closes, &dates);
        let config = StudyConfig::default();
        let first = compute(&p, &[], &config).expect("study");
        let second = compute(&p, &[], &config).expect("study");
        assert_eq!(first, second);
        let portfolio = &first["portfolio"];
        assert_eq!(portfolio["trough_date"].as_i64(), Some(20240104));
        assert_eq!(portfolio["recovery_date"].as_i64(), Some(20240105));
        assert_eq!(first["drawdowns"]["count"].as_u64(), Some(2));
        let worst = &first["drawdowns"]["worst"][0];
        assert_eq!(worst["symbol"].as_str(), Some("AAA"));
        let max_dd = worst["max_drawdown"].as_f64().expect("number");
        assert!((max_dd - (99.0 / 110.0 - 1.0)).abs() < 1e-12);
        assert_eq!(first["factor"], Value::Null);
    }

    #[test]
    fn compare_applies_the_combined_tolerance() {
        let expected = json!({"a": 1.0, "b": 2, "c": [1.5, null]});
        let tiny = json!({"a": 1.0 + 5e-13, "b": 2, "c": [1.5, null]});
        assert!(compare(&tiny, &expected).is_ok());
        let drift = json!({"a": 1.0 + 1e-9, "b": 2, "c": [1.5, null]});
        assert!(compare(&drift, &expected).is_err());
        let count = json!({"a": 1.0, "b": 3, "c": [1.5, null]});
        assert!(compare(&count, &expected).is_err());
        let missing = json!({"a": 1.0, "b": 2});
        assert!(compare(&missing, &expected).is_err());
    }

    #[test]
    fn misaligned_panel_is_rejected() {
        let symbols = vec!["AAA".to_string()];
        let closes = vec![vec![1.0]];
        let dates = vec![20240102, 20240103];
        let p = panel(&symbols, &closes, &dates);
        assert_eq!(
            compute(&p, &[], &StudyConfig::default()),
            Err(StudyError::MisalignedPanel)
        );
    }
}
