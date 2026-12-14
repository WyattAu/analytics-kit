//! Property tests (N-03): overflow/rounding invariants for the
//! analytics core. No fixed expected values — the properties must
//! hold for ALL inputs.
#![cfg(not(target_arch = "wasm32"))] // proptest is a host-only dev-dep

use proptest::prelude::*;

use analytics_kit::concentration::hhi;
use analytics_kit::drawdown::analyze;
use analytics_kit::rolling::{
    rolling_beta, rolling_information_ratio, rolling_tracking_error, ROLLING_ATOL, ROLLING_RTOL,
};

proptest! {
    #![proptest_config(ProptestConfig::with_cases(1024))]

    // Drawdown invariants: fractions in [-1, 0], trough after peak,
    // recovery >= trough.
    #[test]
    fn drawdown_invariants(prices in prop::collection::vec(1.0..1e6f64, 1..200)) {
        let dd = analyze(&prices);
        for u in &dd.underwater {
            prop_assert!(u.fraction <= 0.0 + 1e-12);
            prop_assert!(u.fraction >= -1.0 - 1e-12);
        }
        prop_assert!(dd.trough_index < prices.len());
        if let Some(rec) = dd.recovery_index {
            prop_assert!(rec > dd.trough_index || dd.max_drawdown == 0.0);
        }
    }

    // HHI bounds: with bp weights summing to 10000, HHI is in
    // [10000^2/n, 10000^2] — in particular never negative and never
    // above the single-name cap.
    #[test]
    fn hhi_bounds(weights in prop::collection::vec(1..5000i64, 2..50)) {
        let total: i64 = weights.iter().sum();
        prop_assume!(total > 0);
        // normalise to exactly 10000 bp
        let norm: Vec<i64> = weights
            .iter()
            .map(|&w| (w as i128 * 10_000 / total as i128) as i64)
            .collect();
        let drift: i64 = 10_000 - norm.iter().sum::<i64>();
        let mut w = norm;
        w[0] += drift;
        let h = hhi(&w).expect("normalised weights are valid");
        prop_assert!(h >= 0);
        prop_assert!(h <= 10_000i64 * 10_000);
    }

    // HHI rejects weights that do not sum to 10000 bp.
    #[test]
    fn hhi_rejects_bad_sum(a in 1..9999i64, b in 1..9999i64) {
        prop_assume!(a + b != 10_000);
        prop_assert!(hhi(&[a, b]).is_err());
    }

    // A-04: beta of a series against itself is 1 for every window with
    // variance (constant windows follow the documented zero-denominator
    // convention: 0.0). Within the NS-20 combined tolerance.
    #[test]
    fn rolling_beta_against_self_is_one(
        series in prop::collection::vec(-1.0..1.0f64, 2..80),
        window in 2usize..20,
    ) {
        prop_assume!(window <= series.len());
        let beta = rolling_beta(&series, &series, window);
        prop_assert_eq!(beta.len(), series.len() - window + 1);
        for (i, &b) in beta.iter().enumerate() {
            let w = &series[i..i + window];
            let constant = w.windows(2).all(|p| p[0] == p[1]);
            if constant {
                prop_assert_eq!(b, 0.0);
            } else {
                prop_assert!(
                    (b - 1.0).abs() <= ROLLING_ATOL + ROLLING_RTOL,
                    "beta against self: {b}"
                );
            }
        }
    }

    // A-04: tracking error of two identical series is exactly 0 (NS-19:
    // an exact invariant stays an exact assert).
    #[test]
    fn rolling_tracking_error_of_identical_series_is_zero(
        series in prop::collection::vec(-1.0..1.0f64, 2..80),
        window in 2usize..20,
    ) {
        prop_assume!(window <= series.len());
        for te in rolling_tracking_error(&series, &series, window) {
            prop_assert_eq!(te, 0.0);
        }
    }

    // A-04: the information ratio has the sign of the active mean
    // whenever the active dispersion is positive.
    #[test]
    fn rolling_information_ratio_sign_matches_active_mean(
        asset in prop::collection::vec(-1.0..1.0f64, 2..80),
        benchmark in prop::collection::vec(-1.0..1.0f64, 2..80),
        window in 2usize..20,
    ) {
        let n = asset.len().min(benchmark.len());
        prop_assume!(window <= n);
        for (i, &ir) in rolling_information_ratio(&asset, &benchmark, window).iter().enumerate() {
            let active: Vec<f64> = asset[i..i + window]
                .iter()
                .zip(&benchmark[i..i + window])
                .map(|(&a, &b)| a - b)
                .collect();
            let mean = active.iter().sum::<f64>() / window as f64;
            let sd = (active.iter().map(|d| (d - mean) * (d - mean)).sum::<f64>()
                / window as f64)
                .sqrt();
            if sd > 0.0 {
                if mean > 0.0 {
                    prop_assert!(ir >= 0.0, "ir {ir} for mean {mean}");
                } else if mean < 0.0 {
                    prop_assert!(ir <= 0.0, "ir {ir} for mean {mean}");
                } else {
                    prop_assert_eq!(ir, 0.0);
                }
            }
        }
    }

    // A-04 window monotonicity: one output per full window, and nothing
    // for window 0, 1, or a window longer than the common prefix.
    #[test]
    fn rolling_output_lengths_follow_the_window(
        asset in prop::collection::vec(-1.0..1.0f64, 0..80),
        benchmark in prop::collection::vec(-1.0..1.0f64, 0..80),
        window in 0usize..25,
    ) {
        let n = asset.len().min(benchmark.len());
        let want = if window >= 2 && window <= n { n - window + 1 } else { 0 };
        prop_assert_eq!(rolling_beta(&asset, &benchmark, window).len(), want);
        prop_assert_eq!(rolling_tracking_error(&asset, &benchmark, window).len(), want);
        prop_assert_eq!(rolling_information_ratio(&asset, &benchmark, window).len(), want);
    }

    // A-04: no panics on degenerate input, including NaN, infinities,
    // empty series, and mismatched lengths. Non-finite values propagate
    // (documented NaN policy), they are never silently replaced.
    #[test]
    fn rolling_never_panics(
        asset in prop::collection::vec(prop::num::f64::ANY, 0..40),
        benchmark in prop::collection::vec(prop::num::f64::ANY, 0..40),
        window in 0usize..20,
    ) {
        let _ = rolling_beta(&asset, &benchmark, window);
        let _ = rolling_tracking_error(&asset, &benchmark, window);
        let _ = rolling_information_ratio(&asset, &benchmark, window);
    }
}
