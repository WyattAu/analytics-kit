//! Rolling performance analytics (A-04): rolling beta, tracking error,
//! and information ratio over a fixed observation window.
//!
//! ## Window parameter
//!
//! `window` is the number of observations per estimate. One output is
//! produced per full window, so the output length is
//! `min(asset.len(), benchmark.len()) - window + 1` when `window >= 2`
//! and `window <= min(len)`, and empty otherwise:
//!
//! - `window == 0`: empty. There is no observation to estimate from.
//! - `window == 1`: empty. A variance from one observation is
//!   undefined; the function does not invent one.
//! - `window > n`: empty. No full window exists.
//! - unequal series lengths: the common prefix is used (the tail of the
//!   longer series has no counterpart). The function never panics.
//!
//! ## Estimators (NS-R10)
//!
//! - beta: `cov(asset, benchmark) / var(benchmark)` with population
//!   (1/n) moments; the 1/n factors cancel in the ratio.
//! - tracking error: `sqrt(252) * stdev(active)`, where
//!   `active = asset - benchmark` and `stdev` is the population
//!   standard deviation (1/n), annualised at 252 trading days.
//! - information ratio: `sqrt(252) * mean(active) / stdev(active)`.
//!
//! ## Edge policy (zero denominator resilience, L-1)
//!
//! A zero denominator is defined, never NaN or infinite:
//!
//! - beta: benchmark variance zero (constant benchmark) yields `0.0`.
//! - tracking error: zero active dispersion yields `0.0`.
//! - information ratio: zero active dispersion yields `0.0`.
//!
//! ## NaN policy (NS-23)
//!
//! Non-finite observations are the caller's boundary responsibility:
//! they are not silently replaced. A window containing a NaN or an
//! infinity yields NaN for the affected statistic (IEEE 754
//! propagation); every other window is unaffected.
//!
//! ## Tolerance (NS-20, NS-21)
//!
//! Results are `f64`; a caller comparing them uses the combined form
//! `|actual - expected| <= ROLLING_ATOL + ROLLING_RTOL * |expected|`.
//! The tolerance is several orders of magnitude above the f64 rounding
//! error of a windowed sum (`~1e-16` relative), because the reference
//! implementation sums in a different order; it is far below the
//! smallest difference these statistics discriminate.

use alloc::vec::Vec;

/// Trading days per year used to annualise tracking error and the
/// information ratio.
pub const TRADING_DAYS_PER_YEAR: f64 = 252.0;

/// Absolute component of the combined comparison tolerance (NS-20).
pub const ROLLING_ATOL: f64 = 1e-12;

/// Relative component of the combined comparison tolerance (NS-20).
pub const ROLLING_RTOL: f64 = 1e-12;

/// Rolling single-factor beta over `window` observations:
/// `cov(asset, benchmark) / var(benchmark)`.
///
/// See the [module documentation](self) for the window, edge, and NaN
/// policies. A constant benchmark window yields `0.0` (zero variance
/// carries no beta information).
#[must_use]
pub fn rolling_beta(asset: &[f64], benchmark: &[f64], window: usize) -> Vec<f64> {
    windows(asset, benchmark, window)
        .map(|(a, b)| {
            let ma = mean(a);
            let mb = mean(b);
            let mut cov = 0.0;
            let mut var = 0.0;
            for j in 0..a.len() {
                cov += (a[j] - ma) * (b[j] - mb);
                var += (b[j] - mb) * (b[j] - mb);
            }
            ratio_or_zero(cov, var)
        })
        .collect()
}

/// Rolling annualised tracking error per window: `sqrt(252) * std` of
/// the active returns `asset - benchmark`.
///
/// See the [module documentation](self) for the window, edge, and NaN
/// policies. Zero active dispersion yields `0.0`.
#[must_use]
pub fn rolling_tracking_error(asset: &[f64], benchmark: &[f64], window: usize) -> Vec<f64> {
    windows(asset, benchmark, window)
        .map(|(a, b)| {
            let (_, sd) = active_mean_std(a, b);
            sd * sqrt(TRADING_DAYS_PER_YEAR)
        })
        .collect()
}

/// Rolling annualised information ratio per window:
/// `sqrt(252) * mean(active) / std(active)`.
///
/// See the [module documentation](self) for the window, edge, and NaN
/// policies. Zero active dispersion yields `0.0`.
#[must_use]
pub fn rolling_information_ratio(asset: &[f64], benchmark: &[f64], window: usize) -> Vec<f64> {
    windows(asset, benchmark, window)
        .map(|(a, b)| {
            let (m, sd) = active_mean_std(a, b);
            if sd > 0.0 {
                m * sqrt(TRADING_DAYS_PER_YEAR) / sd
            } else if sd == 0.0 {
                0.0
            } else {
                f64::NAN
            }
        })
        .collect()
}

/// Per-asset rolling-beta heatmap over a shared benchmark: one row per
/// asset (input order), one column per full window.
///
/// Row `i` is exactly `rolling_beta(assets[i], benchmark, window)`, so
/// every row follows the [module](self) window, edge, NaN, and tolerance
/// policies, and all rows have the same length (the common prefix with
/// the benchmark). An empty asset list is an empty matrix; an asset list
/// with no full window is a matrix of empty rows.
#[must_use]
pub fn rolling_beta_heatmap(assets: &[&[f64]], benchmark: &[f64], window: usize) -> Vec<Vec<f64>> {
    assets
        .iter()
        .map(|asset| rolling_beta(asset, benchmark, window))
        .collect()
}

/// `numerator / denominator` with the L-1 zero-denominator convention:
/// a positive denominator divides, an exact zero yields `0.0`, and a
/// non-finite denominator propagates NaN (never a finite substitute).
#[allow(clippy::float_cmp)] // NS-19: == classifies the zero denominator, it does not approximate
fn ratio_or_zero(numerator: f64, denominator: f64) -> f64 {
    if denominator > 0.0 {
        numerator / denominator
    } else if denominator == 0.0 {
        0.0
    } else {
        f64::NAN
    }
}

fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len() as f64
}

/// Population mean and standard deviation (1/n) of the active returns
/// `asset - benchmark`, without allocating.
fn active_mean_std(asset: &[f64], benchmark: &[f64]) -> (f64, f64) {
    let n = asset.len() as f64;
    let mut mean = 0.0;
    for (&a, &b) in asset.iter().zip(benchmark) {
        mean += a - b;
    }
    mean /= n;
    let mut var = 0.0;
    for (&a, &b) in asset.iter().zip(benchmark) {
        let d = (a - b) - mean;
        var += d * d;
    }
    (mean, sqrt(var / n))
}

fn sqrt(x: f64) -> f64 {
    crate::fm::sqrt(x)
}

/// The aligned full windows of both series, or nothing when `window` is
/// 0, 1, or longer than the common prefix.
fn windows<'a>(
    asset: &'a [f64],
    benchmark: &'a [f64],
    window: usize,
) -> impl Iterator<Item = (&'a [f64], &'a [f64])> {
    let n = asset.len().min(benchmark.len());
    let count = if window >= 2 && window <= n {
        n - window + 1
    } else {
        0
    };
    (0..count).map(move |i| (&asset[i..i + window], &benchmark[i..i + window]))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(not(feature = "std"))]
    use alloc::vec;

    #[test]
    fn heatmap_rows_are_the_single_asset_betas() {
        let benchmark = [0.01, -0.02, 0.03, 0.0, 0.02];
        let a = [0.02, -0.03, 0.05, 0.01, 0.01];
        let b = [0.0, 0.01, -0.01, 0.02, 0.03];
        let heatmap = rolling_beta_heatmap(&[&a, &b], &benchmark, 3);
        assert_eq!(heatmap.len(), 2);
        assert_eq!(heatmap[0], rolling_beta(&a, &benchmark, 3));
        assert_eq!(heatmap[1], rolling_beta(&b, &benchmark, 3));
        assert_eq!(heatmap[0].len(), 3);
    }

    #[test]
    fn heatmap_edges() {
        let benchmark = [0.01, -0.02, 0.03];
        assert!(rolling_beta_heatmap(&[], &benchmark, 2).is_empty());
        assert_eq!(
            rolling_beta_heatmap(&[&benchmark], &benchmark, 0),
            vec![Vec::<f64>::new()]
        );
        assert_eq!(
            rolling_beta_heatmap(&[&benchmark], &benchmark, 4),
            vec![Vec::<f64>::new()]
        );
        // A constant benchmark window carries no beta information (L-1).
        let constant = [0.01, 0.01, 0.01];
        assert_eq!(
            rolling_beta_heatmap(&[&benchmark], &constant, 2),
            vec![vec![0.0, 0.0]]
        );
    }
}
