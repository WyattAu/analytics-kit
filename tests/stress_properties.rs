//! A-08 stress replay: algebraic invariants (N-03).
//!
//! The contract under test (see `src/stress.rs`):
//! - linear decomposition: the contributions sum to the portfolio
//!   shock, and each contribution is exactly `w_i * shock_i`;
//! - zero weights contribute nothing;
//! - a single-asset portfolio replays its shock;
//! - monotone in shock magnitude for a non-negative weight;
//! - permutation invariance: relabelling assets does not change the
//!   portfolio shock or the multiset of contributions.
#![cfg(not(target_arch = "wasm32"))] // proptest is a host-only dev-dep

use proptest::prelude::*;

use analytics_kit::stress::{replay_shocks, DrawdownClass, StressResult};

/// Well-formed input pairs: finite weights and shocks of equal length.
fn aligned_inputs() -> impl Strategy<Value = (Vec<f64>, Vec<f64>)> {
    prop::collection::vec((-1e3..1e3f64, -1.0..1.0f64), 0..20)
        .prop_map(|pairs| pairs.into_iter().unzip())
}

/// NS-20 combined comparison for the invariants below.
fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-12 + 1e-12 * b.abs()
}

fn sorted(mut values: Vec<f64>) -> Vec<f64> {
    values.sort_by(f64::total_cmp);
    values
}

fn observe(res: &StressResult) -> Vec<f64> {
    let mut out = Vec::with_capacity(res.per_asset_contribution.len() + 1);
    out.push(res.portfolio_shock);
    out.extend(res.per_asset_contribution.iter().copied());
    out
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]

    #[test]
    fn linear_decomposition((weights, shocks) in aligned_inputs()) {
        let res = replay_shocks(&weights, &shocks).expect("finite input");
        let sum: f64 = res.per_asset_contribution.iter().sum();
        prop_assert!(close(sum, res.portfolio_shock));
        prop_assert_eq!(res.per_asset_contribution.len(), weights.len());
        for i in 0..weights.len() {
            prop_assert_eq!(res.per_asset_contribution[i], weights[i] * shocks[i]);
        }
        prop_assert!(observe(&res).iter().all(|v| v.is_finite()));
    }

    #[test]
    fn zero_weights_contribute_nothing(shocks in prop::collection::vec(-1.0..1.0f64, 0..20)) {
        let weights = vec![0.0; shocks.len()];
        let res = replay_shocks(&weights, &shocks).expect("finite input");
        prop_assert_eq!(res.portfolio_shock, 0.0);
        prop_assert!(res.per_asset_contribution.iter().all(|c| *c == 0.0));
        prop_assert_eq!(res.drawdown_class, DrawdownClass::NoLoss);
    }

    #[test]
    fn single_asset_replays_its_shock(shock in -1.0..1.0f64) {
        let res = replay_shocks(&[1.0], &[shock]).expect("finite input");
        prop_assert_eq!(res.portfolio_shock, shock);
        prop_assert_eq!(res.per_asset_contribution, vec![shock]);
        prop_assert_eq!(res.worst_asset, Some(0));
        let half = replay_shocks(&[0.5], &[shock]).expect("finite input");
        prop_assert_eq!(half.portfolio_shock, 0.5 * shock);
    }

    #[test]
    fn monotone_in_shock_magnitude(
        weight in 0.0..1.0f64,
        shock in -0.5..0.0f64,
    ) {
        let mut previous = f64::INFINITY;
        for k in 1..=5 {
            let res = replay_shocks(&[weight], &[shock * f64::from(k)]).expect("finite input");
            prop_assert!(res.portfolio_shock <= previous);
            previous = res.portfolio_shock;
        }
    }

    #[test]
    fn permutation_invariance((weights, shocks) in aligned_inputs()) {
        let n = weights.len();
        let base = replay_shocks(&weights, &shocks).expect("finite input");
        // rotate by one: a permutation of the asset labels
        let order: Vec<usize> = (0..n).map(|i| (i + 1) % n.max(1)).collect();
        let permuted_weights: Vec<f64> = order.iter().map(|&i| weights[i]).collect();
        let permuted_shocks: Vec<f64> = order.iter().map(|&i| shocks[i]).collect();
        let permuted = replay_shocks(&permuted_weights, &permuted_shocks).expect("finite input");
        prop_assert!(close(permuted.portfolio_shock, base.portfolio_shock));
        let a = sorted(base.per_asset_contribution.clone());
        let b = sorted(permuted.per_asset_contribution.clone());
        prop_assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(&b) {
            prop_assert!(close(*x, *y));
        }
        // the worst asset follows the permutation when the minimum is
        // unique; ties are index-dependent in both implementations
        if let (Some(w), Some(pw)) = (base.worst_asset, permuted.worst_asset) {
            prop_assert!(close(
                permuted.per_asset_contribution[pw],
                base.per_asset_contribution[w]
            ));
            let ties = base
                .per_asset_contribution
                .iter()
                .filter(|c| **c == base.per_asset_contribution[w])
                .count();
            if ties == 1 {
                prop_assert_eq!(order[pw], w);
            }
        }
    }
}
