//! Property tests (N-03): overflow/rounding invariants for the
//! analytics core. No fixed expected values — the properties must
//! hold for ALL inputs.

use proptest::prelude::*;

use analytics_kit::concentration::hhi;
use analytics_kit::drawdown::analyze;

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
}
