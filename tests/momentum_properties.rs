//! A-12 momentum properties (N-03 style): permutation invariance,
//! scale invariance, and monotonicity in the asset return. No fixed
//! expected values: the properties must hold for ALL valid series.
#![cfg(not(target_arch = "wasm32"))] // proptest is a host-only dev-dep

use std::cmp::Ordering;

use proptest::prelude::*;

use analytics_kit::momentum::{
    momentum_signal, relative_strength, rotation_rank, MOMENTUM_ATOL, MOMENTUM_RTOL,
};

/// A strictly positive price series (prices are positive by contract).
fn prices() -> impl Strategy<Value = Vec<f64>> {
    prop::collection::vec(1u32..1_000, 2..12).prop_map(|v| v.into_iter().map(f64::from).collect())
}

proptest! {
    /// Relative strength is unchanged when both series are scaled by
    /// the same positive constant: the ratio cancels it.
    #[test]
    fn scale_invariance(
        asset in prices(),
        benchmark in prices(),
        window in 1usize..=8,
        scale in 1u32..100,
    ) {
        let c = f64::from(scale);
        let scaled_asset: Vec<f64> = asset.iter().map(|x| x * c).collect();
        let scaled_benchmark: Vec<f64> = benchmark.iter().map(|x| x * c).collect();
        let base = relative_strength(&asset, &benchmark, window);
        let scaled = relative_strength(&scaled_asset, &scaled_benchmark, window);
        prop_assert_eq!(base.len(), scaled.len());
        for (expected, actual) in base.iter().zip(&scaled) {
            prop_assert!(
                (actual - expected).abs() <= MOMENTUM_ATOL + MOMENTUM_RTOL * expected.abs(),
                "{actual} vs {expected}"
            );
        }
    }

    /// The ranking is totally ordered by (score descending, name
    /// ascending), so permuting the input assets cannot change it.
    #[test]
    fn ranking_permutation_invariance(
        a in prices(),
        b in prices(),
        c in prices(),
        benchmark in prices(),
        window in 1usize..=6,
    ) {
        let assets = [("a", a.as_slice()), ("b", b.as_slice()), ("c", c.as_slice())];
        let ranking = rotation_rank(&assets, &benchmark, window);
        for pair in ranking.windows(2) {
            let (left, right) = (pair[0], pair[1]);
            let ord = left.1.total_cmp(&right.1);
            prop_assert!(
                ord == Ordering::Greater
                    || (ord == Ordering::Equal && left.0 < right.0),
                "{:?} before {:?}",
                left,
                right
            );
        }
        let mut reversed = assets;
        reversed.reverse();
        prop_assert_eq!(ranking, rotation_rank(&reversed, &benchmark, window));
    }

    /// For a fixed benchmark, raising the asset's final price cannot
    /// lower its momentum signal.
    #[test]
    fn monotone_in_asset_return(
        asset in prices(),
        benchmark in prices(),
        window in 1usize..=6,
        bump in 1u32..100,
    ) {
        let base = momentum_signal(&asset, &benchmark, window);
        let mut raised = asset.clone();
        let last = raised.len() - 1;
        raised[last] *= 1.0 + f64::from(bump) / 100.0;
        let after = momentum_signal(&raised, &benchmark, window);
        prop_assert!(after >= base - MOMENTUM_ATOL, "{after} < {base}");
    }

    /// No panic on adversarial inputs: empty, NaN, infinite, or
    /// mismatched series and any window.
    #[test]
    fn never_panics(
        asset in prop::collection::vec(any::<f64>(), 0..10),
        benchmark in prop::collection::vec(any::<f64>(), 0..10),
        window in 0usize..10,
    ) {
        let _ = relative_strength(&asset, &benchmark, window);
        let _ = momentum_signal(&asset, &benchmark, window);
        let _ = rotation_rank(&[("a", asset.as_slice())], &benchmark, window);
    }
}
