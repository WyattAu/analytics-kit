//! Momentum (A-12): relative strength of an asset vs a benchmark and
//! sector-rotation ranking.
//!
//! ## Definition (NS-R10)
//!
//! For a lookback `window` and an aligned observation index `i`:
//!
//! `RS_i = (P_i / P_{i-window}) / (B_i / B_{i-window}) - 1`
//!
//! the ratio of the two cumulative (gross) returns over the window.
//! One value is produced per observation with a full lookback behind
//! it, so the series length is `n - window` for `n` aligned
//! observations. A positive value means the asset out-returned the
//! benchmark over that window.
//!
//! ## Window and length policy
//!
//! - empty series, `window == 0`, or `window >= n`: empty output. No
//!   full lookback exists, so nothing is invented.
//! - unequal series lengths: the common prefix is used (the tail of the
//!   longer series has no counterpart). The function never panics.
//!
//! ## Edge policy (L-1, zero denominator resilience)
//!
//! A zero benchmark denominator is defined as `0.0`, never infinity or
//! NaN from a zero division: a zero benchmark base price, or a zero
//! benchmark price at `i`, yields `0.0` for that observation.
//!
//! ## NaN policy (NS-23)
//!
//! Non-finite inputs are the caller's boundary responsibility: they are
//! not silently replaced. A NaN anywhere in the window propagates to
//! NaN for that observation (IEEE 754), and every other observation is
//! unaffected.
//!
//! ## Tolerance (NS-20, NS-21)
//!
//! Results are `f64`; a caller comparing them uses the combined form
//! `|actual - expected| <= MOMENTUM_ATOL + MOMENTUM_RTOL * |expected|`.
//! The tolerance sits above the f64 rounding error of the division
//! chain (about `1e-16` relative) because a reference implementation
//! evaluates the same ratio in a different order, and far below the
//! smallest difference a momentum score discriminates.

use alloc::vec::Vec;

/// Absolute component of the combined comparison tolerance (NS-20).
pub const MOMENTUM_ATOL: f64 = 1e-12;

/// Relative component of the combined comparison tolerance (NS-20).
pub const MOMENTUM_RTOL: f64 = 1e-12;

/// Rolling relative strength series: `(P_i / P_{i-window}) /
/// (B_i / B_{i-window}) - 1` per observation with a full lookback.
///
/// See the [module documentation](self) for the window, length, L-1,
/// and NaN policies.
#[must_use]
pub fn relative_strength(
    asset_prices: &[f64],
    benchmark_prices: &[f64],
    window: usize,
) -> Vec<f64> {
    let n = asset_prices.len().min(benchmark_prices.len());
    if window == 0 || n <= window {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(n - window);
    for i in window..n {
        let asset_base = asset_prices[i - window];
        let benchmark_base = benchmark_prices[i - window];
        let benchmark_now = benchmark_prices[i];
        // L-1: a zero benchmark denominator is defined, not divided by.
        if benchmark_base == 0.0 || benchmark_now == 0.0 {
            out.push(0.0);
            continue;
        }
        let asset_return = asset_prices[i] / asset_base - 1.0;
        let benchmark_return = benchmark_now / benchmark_base - 1.0;
        out.push((1.0 + asset_return) / (1.0 + benchmark_return) - 1.0);
    }
    out
}

/// The latest relative-strength value: the momentum signal.
///
/// `0.0` when there is no full lookback (empty series, `window == 0`,
/// or `window >= n`): no evidence is neutral, not negative (L-1). The
/// L-1 and NaN policies of [`relative_strength`] apply unchanged.
#[must_use]
pub fn momentum_signal(asset_prices: &[f64], benchmark_prices: &[f64], window: usize) -> f64 {
    relative_strength(asset_prices, benchmark_prices, window)
        .last()
        .copied()
        .unwrap_or(0.0)
}

/// Sector-rotation ranking: assets ordered by momentum signal,
/// descending.
///
/// Ties are broken by name ascending (byte order), and `total_cmp`
/// orders NaN rather than leaving the sort order unspecified, so the
/// result is deterministic for every input. An asset with no full
/// lookback scores `0.0` (see [`momentum_signal`]); duplicate names are
/// the caller's contract (the widget rejects them).
#[must_use]
pub fn rotation_rank<'a>(
    assets: &[(&'a str, &[f64])],
    benchmark: &[f64],
    window: usize,
) -> Vec<(&'a str, f64)> {
    let mut ranked: Vec<(&str, f64)> = assets
        .iter()
        .map(|&(name, prices)| (name, momentum_signal(prices, benchmark, window)))
        .collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(b.0)));
    ranked
}
