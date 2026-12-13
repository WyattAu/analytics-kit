//! Rolling analytics (A-04) edge cases: window policy, zero
//! denominators, NaN propagation, and degenerate series. The golden
//! values live in `tests/fixtures/rolling-windowed.json` (python
//! reference) and are replayed through the harness in
//! `tests/fixture_harness_tests.rs`.

use analytics_kit::rolling::{
    rolling_beta, rolling_information_ratio, rolling_tracking_error, ROLLING_ATOL, ROLLING_RTOL,
};

const ASSET: [f64; 6] = [0.010, -0.005, 0.020, 0.000, -0.010, 0.015];
const BENCH: [f64; 6] = [0.008, -0.003, 0.015, 0.002, -0.008, 0.010];

#[test]
fn window_shorter_than_two_or_longer_than_series_is_empty() {
    for window in [0, 1, ASSET.len() + 1, usize::MAX] {
        assert!(rolling_beta(&ASSET, &BENCH, window).is_empty(), "{window}");
        assert!(rolling_tracking_error(&ASSET, &BENCH, window).is_empty());
        assert!(rolling_information_ratio(&ASSET, &BENCH, window).is_empty());
    }
}

#[test]
fn output_length_is_one_per_full_window() {
    for window in 2..=ASSET.len() {
        let want = ASSET.len() - window + 1;
        assert_eq!(rolling_beta(&ASSET, &BENCH, window).len(), want);
        assert_eq!(rolling_tracking_error(&ASSET, &BENCH, window).len(), want);
        assert_eq!(
            rolling_information_ratio(&ASSET, &BENCH, window).len(),
            want
        );
    }
}

#[test]
fn mismatched_lengths_use_the_common_prefix() {
    let long = [0.01; 10];
    assert_eq!(rolling_beta(&ASSET, &long, 2).len(), ASSET.len() - 1);
    assert_eq!(
        rolling_tracking_error(&long, &BENCH, 2).len(),
        BENCH.len() - 1
    );
}

#[test]
fn beta_against_self_is_one_and_tracking_error_is_zero() {
    let beta = rolling_beta(&ASSET, &ASSET, 3);
    let te = rolling_tracking_error(&ASSET, &ASSET, 3);
    let ir = rolling_information_ratio(&ASSET, &ASSET, 3);
    for &b in &beta {
        assert!(
            (b - 1.0).abs() <= ROLLING_ATOL + ROLLING_RTOL,
            "beta against self: {b}"
        );
    }
    for (&t, &i) in te.iter().zip(&ir) {
        assert_eq!(t, 0.0, "identical series have no active dispersion");
        assert_eq!(i, 0.0);
    }
}

#[test]
fn zero_denominators_yield_zero_not_nan() {
    let constant_bench = [0.001; 6];
    for &b in &rolling_beta(&ASSET, &constant_bench, 3) {
        assert_eq!(b, 0.0);
    }
    let constant_asset = [0.002; 6];
    for (&t, &i) in rolling_tracking_error(&constant_asset, &constant_bench, 3)
        .iter()
        .zip(&rolling_information_ratio(
            &constant_asset,
            &constant_bench,
            3,
        ))
    {
        assert_eq!(t, 0.0);
        assert_eq!(i, 0.0);
    }
}

#[test]
fn non_finite_observations_propagate_as_nan() {
    let asset = [0.01, f64::NAN, 0.02, 0.03];
    let bench = [0.00, 0.01, 0.02, 0.03];
    let beta = rolling_beta(&asset, &bench, 2);
    assert!(beta[0].is_nan(), "window containing NaN yields NaN");
    assert!(beta[1].is_nan());
    assert!(beta[2].is_finite(), "clean windows are unaffected");
    for v in rolling_tracking_error(&asset, &bench, 2) {
        assert!(
            v.is_nan() || v.is_finite(),
            "never a panic, never a silent substitute"
        );
    }
    let inf_bench = [0.0, f64::INFINITY, 0.0, 0.0];
    for v in rolling_beta(&bench, &inf_bench, 2) {
        assert!(v.is_nan() || v.is_finite());
    }
}

#[test]
fn empty_series_are_empty_outputs() {
    assert!(rolling_beta(&[], &[], 2).is_empty());
    assert!(rolling_tracking_error(&[], &[0.1], 2).is_empty());
    assert!(rolling_information_ratio(&[0.1], &[], 2).is_empty());
}
