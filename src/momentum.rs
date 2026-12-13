//! Momentum (A-12): relative strength of an asset vs a benchmark
//! over `n_days` — the ratio form
//! `RS = (1 + R_asset) / (1 + R_bench) − 1` measured over a rolling
//! lookback of n_days. One output per observation with a full
//! lookback behind it.

use alloc::vec::Vec;
/// Rolling relative strength series. Length =
/// `closes.len() − n_days` (or 0 when there is no full lookback).
#[must_use]
pub fn relative_strength(closes: &[f64], benchmark_closes: &[f64], n_days: usize) -> Vec<f64> {
    assert_eq!(
        closes.len(),
        benchmark_closes.len(),
        "series must be equal length"
    );
    let mut out = Vec::new();
    if closes.len() <= n_days {
        return out;
    }
    for i in n_days..closes.len() {
        let a = closes[i] / closes[i - n_days] - 1.0;
        let b = benchmark_closes[i] / benchmark_closes[i - n_days] - 1.0;
        out.push((1.0 + a) / (1.0 + b) - 1.0);
    }
    out
}
