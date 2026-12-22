//! Property tests for the efficient frontier (A-10, N-03): no fixed
//! expected values, the invariants must hold for all positive-definite
//! systems.
#![cfg(not(target_arch = "wasm32"))] // proptest is a host-only dev-dep

use proptest::prelude::*;

use analytics_kit::frontier::{frontier_points, max_sharpe, portfolio_stats, tangency_weights};

/// Absolute slack for the property assertions (NS-20/NS-24): frontier
/// quantities are f64 sums of at most n products over well-conditioned
/// systems, so accumulated error stays far below this, while a wrong
/// ordering or a wrong solver diverges at O(1e-2) or more.
const PROP_ATOL: f64 = 1e-9;

/// Relative slack paired with [`PROP_ATOL`] (NS-20 combined form).
const PROP_RTOL: f64 = 1e-9;

/// A random positive-definite system: `Σ = L L′ + diag(d)` with `L`
/// lower triangular and `d > 0`, so every generated covariance is SPD
/// by construction. Also returns a random asset permutation as an
/// index order.
fn pd_system() -> impl Strategy<Value = (Vec<f64>, Vec<Vec<f64>>, Vec<usize>)> {
    (2usize..6).prop_flat_map(|n| {
        (
            prop::collection::vec(-0.2..0.3f64, n),
            prop::collection::vec(-0.1..0.1f64, n * n),
            prop::collection::vec(0.05..0.5f64, n),
            prop::collection::vec(0u32..1_000, n),
        )
            .prop_map(move |(mu, l, d, keys)| {
                let mut cov = vec![vec![0.0; n]; n];
                for i in 0..n {
                    for j in 0..n {
                        let mut s = 0.0;
                        for k in 0..n {
                            let lik = if k <= i { l[i * n + k] } else { 0.0 };
                            let ljk = if k <= j { l[j * n + k] } else { 0.0 };
                            s += lik * ljk;
                        }
                        cov[i][j] = s;
                    }
                    cov[i][i] += d[i];
                }
                let mut order: Vec<usize> = (0..n).collect();
                order.sort_by_key(|&i| keys[i]);
                (mu, cov, order)
            })
    })
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]

    /// The frontier is sampled on the efficient half: risk is
    /// non-decreasing with target return.
    #[test]
    fn frontier_risk_is_non_decreasing((mu, cov, _order) in pd_system()) {
        let pts = frontier_points(&mu, &cov, 25).expect("SPD system has a frontier");
        for pair in pts.windows(2) {
            prop_assert!(
                pair[1].0 >= pair[0].0 - PROP_ATOL,
                "risk decreased: {} -> {} ({mu:?})",
                pair[0].0,
                pair[1].0
            );
        }
    }

    /// The first sampled point is the global minimum-variance portfolio.
    #[test]
    fn first_point_is_min_variance((mu, cov, _order) in pd_system()) {
        let pts = frontier_points(&mu, &cov, 25).expect("SPD system has a frontier");
        for (risk, _) in &pts {
            prop_assert!(*risk >= pts[0].0 - PROP_ATOL);
        }
    }

    /// The tangency portfolio maximizes Sharpe: no frontier point beats
    /// the maximum Sharpe ratio.
    #[test]
    fn tangency_maximizes_sharpe(
        (mu, cov, _order) in pd_system(),
        rf in -0.05..0.1f64,
    ) {
        let pts = frontier_points(&mu, &cov, 25).expect("SPD system has a frontier");
        let sr = max_sharpe(&mu, &cov, rf).expect("finite");
        for (risk, ret) in &pts {
            if *risk > 0.0 {
                let sharpe = (ret - rf) / risk;
                prop_assert!(
                    sharpe <= sr + PROP_ATOL,
                    "frontier Sharpe {sharpe} beats max {sr}"
                );
            }
        }
    }

    /// Asset order is irrelevant: permuting assets permutes the tangency
    /// weights and leaves the frontier points unchanged.
    #[test]
    fn frontier_is_permutation_invariant(
        (mu, cov, order) in pd_system(),
        rf in -0.05..0.1f64,
    ) {
        let perm_mu: Vec<f64> = order.iter().map(|&i| mu[i]).collect();
        let perm_cov: Vec<Vec<f64>> = order
            .iter()
            .map(|&i| order.iter().map(|&j| cov[i][j]).collect())
            .collect();

        let base = frontier_points(&mu, &cov, 10).expect("SPD");
        let perm = frontier_points(&perm_mu, &perm_cov, 10).expect("SPD");
        for (a, b) in base.iter().zip(&perm) {
            let tol = PROP_ATOL + PROP_RTOL * a.0.abs();
            prop_assert!((a.0 - b.0).abs() <= tol, "risk {} vs {}", a.0, b.0);
            let tol = PROP_ATOL + PROP_RTOL * a.1.abs();
            prop_assert!((a.1 - b.1).abs() <= tol, "ret {} vs {}", a.1, b.1);
        }

        match (
            tangency_weights(&mu, &cov, rf),
            tangency_weights(&perm_mu, &perm_cov, rf),
        ) {
            (Ok(w), Ok(wp)) => {
                for (i, &o) in order.iter().enumerate() {
                    // NS-20 combined form: the near-singular tangency
                    // direction is normalized by a tiny sum, so a weight
                    // can be O(1e4) and absolute-only slack would be
                    // below the solver's rounding.
                    let tol = PROP_ATOL + PROP_RTOL * w[o].abs();
                    prop_assert!(
                        (wp[i] - w[o]).abs() <= tol,
                        "permuted weight {i} differs: {} vs {}", wp[i], w[o]
                    );
                }
            }
            (Err(_), Err(_)) => {} // degenerate in both labellings
            (a, b) => prop_assert!(false, "one side degenerate only: {a:?} {b:?}"),
        }
    }

    /// Two-asset case: the minimum-variance point matches the closed
    /// form exactly (up to float tolerance).
    #[test]
    fn two_asset_min_variance_matches_closed_form(
        mu in prop::collection::vec(-0.2..0.3f64, 2),
        s1 in 0.05..0.5f64,
        s2 in 0.05..0.5f64,
        rho in -0.9..0.9f64,
    ) {
        let cov = vec![vec![s1 * s1, rho * s1 * s2], vec![rho * s1 * s2, s2 * s2]];
        let w1 = (cov[1][1] - cov[0][1]) / (cov[0][0] + cov[1][1] - 2.0 * cov[0][1]);
        let w = vec![w1, 1.0 - w1];
        let (ret, var) = portfolio_stats(&w, &mu, &cov);
        let pts = frontier_points(&mu, &cov, 1).expect("SPD 2x2");
        prop_assert!((pts[0].0 - var.sqrt()).abs() <= PROP_ATOL);
        prop_assert!((pts[0].1 - ret).abs() <= PROP_ATOL);
    }

    /// The tangency weights sum to one and reproduce the maximum Sharpe
    /// ratio in magnitude (the sign depends on the fully-invested
    /// normalization).
    #[test]
    fn tangency_weights_reproduce_max_sharpe(
        (mu, cov, _order) in pd_system(),
        rf in -0.05..0.1f64,
    ) {
        let sr = max_sharpe(&mu, &cov, rf).expect("finite");
        if let Ok(w) = tangency_weights(&mu, &cov, rf) {
            let total: f64 = w.iter().sum();
            prop_assert!((total - 1.0).abs() <= PROP_ATOL);
            let (ret, var) = portfolio_stats(&w, &mu, &cov);
            let sd = var.max(0.0).sqrt();
            if sd > 0.0 {
                prop_assert!((((ret - rf) / sd).abs() - sr).abs() <= PROP_ATOL);
            }
        }
    }

    /// `n_points` is the exact sample count; 0 is empty and 1 is the
    /// minimum-variance point.
    #[test]
    fn point_count_follows_n_points((mu, cov, _order) in pd_system()) {
        prop_assert!(frontier_points(&mu, &cov, 0).expect("SPD").is_empty());
        prop_assert_eq!(frontier_points(&mu, &cov, 1).expect("SPD").len(), 1);
        prop_assert_eq!(frontier_points(&mu, &cov, 7).expect("SPD").len(), 7);
    }
}
