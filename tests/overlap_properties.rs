//! A-11 overlap properties (N-03 style): symmetry, unit diagonal,
//! bounds, permutation invariance, and the Jaccard-distance metric
//! triangle. No fixed expected values: the properties must hold for
//! ALL valid holdings.
#![cfg(not(target_arch = "wasm32"))] // proptest is a host-only dev-dep

use std::collections::BTreeSet;

use proptest::prelude::*;

use analytics_kit::overlap::{
    jaccard, jaccard_matrix, overlap_matrix, Holdings, Matrix, OVERLAP_ATOL,
};

fn holdings() -> impl Strategy<Value = Holdings> {
    prop::collection::btree_map("[A-Z]{1,4}", 0.001..100.0f64, 1..20)
}

fn portfolios() -> impl Strategy<Value = Vec<Holdings>> {
    prop::collection::vec(holdings(), 1..8)
}

fn check_matrix_invariants(m: &Matrix) {
    let n = m.dim();
    assert!(m.is_symmetric(0.0), "matrix is not exactly symmetric");
    for i in 0..n {
        assert_eq!(m.get(i, i), Some(1.0), "diagonal must be exactly 1");
        for j in 0..n {
            let v = m.get(i, j).expect("in range");
            assert!((0.0..=1.0).contains(&v), "entry out of bounds: {v}");
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]

    #[test]
    fn weighted_matrix_invariants(ps in portfolios()) {
        let m = overlap_matrix(&ps).expect("generated portfolios are valid");
        check_matrix_invariants(&m);
    }

    #[test]
    fn jaccard_matrix_invariants(ps in portfolios()) {
        let m = jaccard_matrix(&ps).expect("generated portfolios are valid");
        check_matrix_invariants(&m);
    }

    #[test]
    fn permutation_invariance(ps in portfolios()) {
        let w = overlap_matrix(&ps).expect("valid");
        let j = jaccard_matrix(&ps).expect("valid");
        let reversed: Vec<Holdings> = ps.iter().rev().cloned().collect();
        let wr = overlap_matrix(&reversed).expect("valid");
        let jr = jaccard_matrix(&reversed).expect("valid");
        let n = ps.len();
        for i in 0..n {
            for k in 0..n {
                let we = w.get(i, k).expect("in range");
                let wrr = wr.get(n - 1 - i, n - 1 - k).expect("in range");
                prop_assert!((we - wrr).abs() <= OVERLAP_ATOL, "{we} vs {wrr}");
                let je = j.get(i, k).expect("in range");
                let jrr = jr.get(n - 1 - i, n - 1 - k).expect("in range");
                prop_assert!((je - jrr).abs() <= OVERLAP_ATOL, "{je} vs {jrr}");
            }
        }
    }

    #[test]
    fn jaccard_distance_satisfies_the_triangle(
        a in prop::collection::btree_set("[A-Z]{1,4}", 0..10),
        b in prop::collection::btree_set("[A-Z]{1,4}", 0..10),
        c in prop::collection::btree_set("[A-Z]{1,4}", 0..10),
    ) {
        // 1 - Jaccard is a metric: d(a,b) + d(b,c) >= d(a,c).
        let d = |x: &BTreeSet<String>, y: &BTreeSet<String>| 1.0 - jaccard(x, y);
        prop_assert!(d(&a, &b) + d(&b, &c) >= d(&a, &c) - 1e-12);
    }

    #[test]
    fn jaccard_is_bounded_and_reflexive(
        a in prop::collection::btree_map("[A-Z]{1,4}", 0.001..100.0f64, 0..10),
        b in prop::collection::btree_map("[A-Z]{1,4}", 0.001..100.0f64, 0..10),
    ) {
        let sa: BTreeSet<String> = a.keys().cloned().collect();
        let sb: BTreeSet<String> = b.keys().cloned().collect();
        let j = jaccard(&sa, &sb);
        prop_assert!((0.0..=1.0).contains(&j));
        prop_assert_eq!(j, jaccard(&sb, &sa));
        prop_assert!((jaccard(&sa, &sa) - 1.0).abs() <= OVERLAP_ATOL);
    }

    #[test]
    fn invalid_weights_are_rejected(ps in portfolios(), bad in 0usize..8) {
        // A negative weight anywhere is an error, never a score.
        prop_assume!(bad < ps.len());
        let mut broken = ps.clone();
        broken[bad].insert("ZZZZ".into(), -1.0);
        prop_assert!(overlap_matrix(&broken).is_err());
        prop_assert!(jaccard_matrix(&broken).is_err());
    }
}
