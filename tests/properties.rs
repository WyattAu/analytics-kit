//! N-03 property-suite scaffold: the reusable contract for analytics
//! functions, with its first seven consumers (drawdown, HHI, rolling
//! beta, Cornish-Fisher VaR, omega surface, historical VaR, rolling-beta
//! heatmap).
//!
//! ## Scaffold contract
//!
//! [`analytics_properties!`] enrolls one entry point and generates a
//! proptest case over adversarial inputs. For every generated input:
//!
//! 1. **No panic.** The call returns for empty, constant,
//!    NaN-containing, infinite, and extreme-magnitude inputs. A panic
//!    fails the case, so "returns" is the whole assertion.
//! 2. **Finite in, finite-or-documented-NaN out.** When the input is
//!    well formed (the predicate the consumer passes: finite
//!    observations inside `FINITE_BOUND`, plus the function's
//!    structural preconditions), every observed output value is finite
//!    or NaN. An infinity is never acceptable from a well-formed input;
//!    NaN is acceptable only where the function documents propagation
//!    (NUMERIC-STANDARD NS-23).
//!
//! Scale invariance is a per-function claim, not part of the macro: a
//! consumer that claims it writes a property beside its enrollment with
//! the documented combined tolerance (NS-20). The five consumers:
//!
//! - **drawdown**: scale invariant under a positive price rescale
//!   (fractions are ratios).
//! - **HHI**: *no* scale invariance claimed. Basis-point weights are an
//!   exact share domain summing to 10000; rescaling is not a valid
//!   operation. Permutation invariance is asserted instead.
//! - **rolling beta**: scale invariant under an exact power-of-two
//!   rescale of the asset series, `beta(k a, b) = k beta(a, b)`; the
//!   assertion is exact because power-of-two scaling commutes with
//!   every IEEE 754 operation the estimator performs (NS-19 legal:
//!   bit-identical replay).
//! - **Cornish-Fisher VaR/ES**: scale invariant under a positive
//!   return rescale for series whose shape is numerically determined
//!   (dispersion above the rounding floor).
//! - **omega surface**: scale invariant under a power-of-two rescale of
//!   both the sample and the threshold (exact in IEEE 754); monotone
//!   non-increasing in the threshold; and zero-denominator resilient
//!   (L-1: an all-gains sample saturates at the documented finite
//!   value, never `+infinity`).
//! - **historical VaR**: bounded by the observed sample support
//!   (never extrapolates) and monotone non-decreasing in the confidence.
//! - **rolling-beta heatmap**: exactly the stack of the per-asset rows
//!   `rolling_beta(asset, benchmark, window)`, one row per asset.
//!
//! `tests/property_tests.rs` keeps the per-function invariant suite
//! (bounds, signs, lengths); this file is the general contract.
#![cfg(not(target_arch = "wasm32"))] // proptest is a host-only dev-dep

use proptest::prelude::*;

use analytics_kit::attribution::{brinson, Brinson, BrinsonError, IDENTITY_ATOL, IDENTITY_RTOL};
use analytics_kit::concentration::{hhi, ConcentrationError};
use analytics_kit::drawdown::{analyze, Drawdown};
use analytics_kit::omega::{omega, omega_surface, OMEGA_SATURATED};
use analytics_kit::rolling::{rolling_beta, rolling_beta_heatmap};
use analytics_kit::stylebox::{
    classify, classify_with_threshold, style_cells, style_score, stylebox_from_loadings, Loadings,
    StyleScore,
};
use analytics_kit::tail::{cornish_fisher_var, historical_var, CornishFisherVar, VarResult};

/// Bound on well-formed f64 observations: large enough to exercise
/// magnitudes, small enough that squaring and summing cannot overflow.
const FINITE_BOUND: f64 = 1e3;

/// The well-formed numeric domain for the finite-output half of the
/// contract: finite and inside `FINITE_BOUND`.
fn bounded(xs: &[f64]) -> bool {
    xs.iter().all(|x| x.is_finite() && x.abs() <= FINITE_BOUND)
}

/// Adversarial and well-formed f64 series in one strategy: empty,
/// constant, NaN, infinities, arbitrary bit patterns, and bounded
/// finite values.
fn f64_series() -> impl Strategy<Value = Vec<f64>> {
    prop_oneof![
        Just(Vec::new()),
        Just(vec![0.0; 8]),
        Just(vec![2.0; 8]),
        Just(vec![f64::NAN; 8]),
        Just(vec![f64::INFINITY; 4]),
        Just(vec![f64::NEG_INFINITY, -1.0, 1.0]),
        prop::collection::vec(prop::num::f64::ANY, 0..40),
        prop::collection::vec(-FINITE_BOUND..FINITE_BOUND, 0..40),
    ]
}

/// Normalise positive weights to exactly 10000 bp (the HHI domain).
fn normalize_bp(weights: &[i64]) -> Vec<i64> {
    let total: i64 = weights.iter().sum();
    let mut out: Vec<i64> = weights.iter().map(|&w| w * 10_000 / total).collect();
    let drift = 10_000 - out.iter().sum::<i64>();
    out[0] += drift;
    out
}

/// Normalise positive shares to sum to one (the attribution domain).
fn normalize_shares(weights: &[f64]) -> Vec<f64> {
    let total: f64 = weights.iter().sum();
    weights.iter().map(|w| w / total).collect()
}

/// Adversarial and well-formed basis-point weight vectors.
fn bp_weights() -> impl Strategy<Value = Vec<i64>> {
    prop_oneof![
        Just(Vec::new()),
        Just(vec![10_000]),
        Just(vec![i64::MAX, i64::MAX]),
        Just(vec![-1, 10_001]),
        prop::collection::vec(prop::num::i64::ANY, 0..12),
        prop::collection::vec(1i64..5_000, 2..12).prop_map(|w| normalize_bp(&w)),
    ]
}

fn rolling_input() -> impl Strategy<Value = (Vec<f64>, Vec<f64>, usize)> {
    (
        f64_series(),
        f64_series(),
        prop_oneof![Just(0usize), Just(1), Just(2), Just(60), 0usize..25],
    )
}

fn tail_input() -> impl Strategy<Value = (Vec<f64>, f64)> {
    (
        f64_series(),
        prop_oneof![
            Just(0.95),
            Just(0.99),
            Just(0.0),
            Just(1.0),
            Just(f64::NAN),
            Just(-1.0),
            Just(2.0),
            0.01f64..0.99,
        ],
    )
}

fn heatmap_input() -> impl Strategy<Value = (Vec<Vec<f64>>, Vec<f64>, usize)> {
    (
        prop::collection::vec(f64_series(), 0..4),
        f64_series(),
        prop_oneof![Just(0usize), Just(1), Just(2), Just(60), 0usize..25],
    )
}

fn drawdown_observe(dd: &Drawdown) -> Vec<f64> {
    let mut out = Vec::with_capacity(dd.underwater.len() + 1);
    out.push(dd.max_drawdown);
    out.extend(dd.underwater.iter().map(|u| u.fraction));
    out
}

fn tail_observe(out: &VarResult<CornishFisherVar>) -> Vec<f64> {
    match out {
        Ok(v) => vec![
            v.mean,
            v.sigma,
            v.skew,
            v.excess_kurtosis,
            v.z,
            v.z_cf,
            v.var,
            v.es,
        ],
        Err(_) => Vec::new(),
    }
}

/// The scaffold: enroll one entry point.
///
/// See the module documentation for the contract. `well_formed` decides
/// which generated inputs carry the finite-output obligation; the
/// no-panic half applies to every input.
macro_rules! analytics_properties {
    (
        $name:ident,
        input: $strategy:expr,
        well_formed: $well_formed:expr,
        call: $call:expr,
        observe: $observe:expr $(,)?
    ) => {
        proptest! {
            #![proptest_config(ProptestConfig::with_cases(256))]

            #[test]
            fn $name(input in $strategy) {
                let output = ($call)(input.clone());
                if ($well_formed)(&input) {
                    for observed in ($observe)(&output) {
                        prop_assert!(
                            observed.is_finite() || observed.is_nan(),
                            "well-formed input {:?} produced a non-finite, non-NaN output: {}",
                            input,
                            observed
                        );
                    }
                }
            }
        }
    };
}

// Consumer 1: drawdown. The well-formed domain is a non-negative price
// or NAV series: with a non-negative running peak every underwater
// fraction is in [-1, 0] and finite.
analytics_properties!(
    drawdown_contract,
    input: f64_series(),
    well_formed: |prices: &Vec<f64>| {
        prices
            .iter()
            .all(|p| p.is_finite() && (0.0..=FINITE_BOUND).contains(p))
    },
    call: |prices: Vec<f64>| analyze(&prices),
    observe: |dd: &Drawdown| drawdown_observe(dd),
);

// Consumer 2: HHI. Well formed: bp weights, non-negative, summing to
// 10000. The i64 domain is exact, so the observation is exact.
analytics_properties!(
    hhi_contract,
    input: bp_weights(),
    well_formed: |w: &Vec<i64>| {
        !w.is_empty()
            && w.iter().all(|&x| x >= 0)
            && w.iter().try_fold(0i64, |acc, &x| acc.checked_add(x)) == Some(10_000)
    },
    call: |w: Vec<i64>| hhi(&w),
    observe: |out: &Result<i64, ConcentrationError>| {
        out.iter().map(|&v| v as f64).collect::<Vec<_>>()
    },
);

// Consumer 3: rolling beta.
analytics_properties!(
    rolling_beta_contract,
    input: rolling_input(),
    well_formed: |input: &(Vec<f64>, Vec<f64>, usize)| {
        let (asset, benchmark, window) = input;
        bounded(asset)
            && bounded(benchmark)
            && *window >= 2
            && *window <= asset.len().min(benchmark.len())
    },
    call: |(asset, benchmark, window): (Vec<f64>, Vec<f64>, usize)| {
        rolling_beta(&asset, &benchmark, window)
    },
    observe: |out: &Vec<f64>| out.clone(),
);

// Consumer 4: Cornish-Fisher VaR/ES. Well formed: finite returns and a
// confidence strictly inside (0, 1).
analytics_properties!(
    tail_contract,
    input: tail_input(),
    well_formed: |input: &(Vec<f64>, f64)| {
        let (returns, confidence) = input;
        bounded(returns) && *confidence > 0.0 && *confidence < 1.0
    },
    call: |(returns, confidence): (Vec<f64>, f64)| cornish_fisher_var(&returns, confidence),
    observe: |out: &VarResult<CornishFisherVar>| tail_observe(out),
);

// Consumer 6: historical VaR. Well formed: a non-empty finite sample
// and a confidence strictly inside (0, 1); the estimate is then one
// order statistic or an interpolation of two neighbours, so finite.
analytics_properties!(
    historical_var_contract,
    input: tail_input(),
    well_formed: |input: &(Vec<f64>, f64)| {
        let (returns, confidence) = input;
        !returns.is_empty() && bounded(returns) && *confidence > 0.0 && *confidence < 1.0
    },
    call: |(returns, confidence): (Vec<f64>, f64)| historical_var(&returns, confidence),
    observe: |out: &VarResult<f64>| out.iter().copied().collect::<Vec<_>>(),
);

// Consumer 7: rolling-beta heatmap. Well formed: finite bounded rows and
// benchmark with a window that fits every asset's common prefix.
analytics_properties!(
    rolling_beta_heatmap_contract,
    input: heatmap_input(),
    well_formed: |input: &(Vec<Vec<f64>>, Vec<f64>, usize)| {
        let (assets, benchmark, window) = input;
        assets.iter().all(|asset| bounded(asset))
            && bounded(benchmark)
            && *window >= 2
            && assets
                .iter()
                .all(|asset| *window <= asset.len().min(benchmark.len()))
    },
    call: |(assets, benchmark, window): (Vec<Vec<f64>>, Vec<f64>, usize)| {
        let refs: Vec<&[f64]> = assets.iter().map(Vec::as_slice).collect();
        rolling_beta_heatmap(&refs, &benchmark, window)
    },
    observe: |out: &Vec<Vec<f64>>| out.iter().flatten().copied().collect::<Vec<f64>>(),
);

// Consumer 5: omega surface. Well formed: a non-empty finite sample and
// finite thresholds. Every value is then finite: the saturation policy
// refuses an infinity from an all-gains sample (L-1), and no NaN can
// arise without a NaN input.
analytics_properties!(
    omega_contract,
    input: (f64_series(), f64_series()),
    well_formed: |input: &(Vec<f64>, Vec<f64>)| {
        let (returns, thresholds) = input;
        !returns.is_empty() && bounded(returns) && bounded(thresholds)
    },
    call: |(returns, thresholds): (Vec<f64>, Vec<f64>)| omega_surface(&returns, &thresholds),
    observe: |surface: &Vec<(f64, f64)>| {
        surface.iter().flat_map(|&(t, v)| [t, v]).collect::<Vec<_>>()
    },
);

// Consumer 6: Brinson-Fachler attribution. Well formed: finite bounded
// weights and returns (the call truncates to the common length, so the
// length policy is exercised by the dedicated property below).
analytics_properties!(
    brinson_contract,
    input: (f64_series(), f64_series(), f64_series(), f64_series()),
    well_formed: |input: &(Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>)| {
        let (pw, bw, pr, br) = input;
        bounded(pw) && bounded(bw) && bounded(pr) && bounded(br)
    },
    call: |(pw, bw, pr, br): (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>)| {
        let n = pw.len().min(bw.len()).min(pr.len()).min(br.len());
        brinson(&pw[..n], &bw[..n], &pr[..n], &br[..n])
    },
    observe: |out: &Result<Brinson, BrinsonError>| {
        out.iter()
            .flat_map(|b| {
                [
                    b.allocation,
                    b.selection,
                    b.interaction,
                    b.total_active,
                    b.portfolio_return,
                    b.benchmark_return,
                ]
            })
            .collect::<Vec<_>>()
    },
);

proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]

    // Drawdown scale invariance: a positive price rescale leaves every
    // fraction unchanged (ratios of same-scale quantities).
    #[test]
    fn drawdown_is_scale_invariant(
        prices in prop::collection::vec(1e-6..FINITE_BOUND, 0..40),
        k in 1e-3..1e3f64,
    ) {
        let base = analyze(&prices);
        let scaled: Vec<f64> = prices.iter().map(|p| p * k).collect();
        let rescaled = analyze(&scaled);
        prop_assert!((base.max_drawdown - rescaled.max_drawdown).abs() <= 1e-12);
        prop_assert_eq!(base.underwater.len(), rescaled.underwater.len());
        for (a, b) in base.underwater.iter().zip(&rescaled.underwater) {
            prop_assert!((a.fraction - b.fraction).abs() <= 1e-12);
        }
    }

    // HHI claims no scale invariance (basis points are an exact share
    // domain), but the index is a sum of squares: order-independent.
    #[test]
    fn hhi_is_permutation_invariant(weights in prop::collection::vec(1i64..5_000, 2..12)) {
        let w = normalize_bp(&weights);
        let mut permuted = w.clone();
        permuted.reverse();
        prop_assert_eq!(hhi(&w).ok(), hhi(&permuted).ok());
    }

    // Rolling beta: homogeneous of degree one in the asset series. The
    // rescale is a power of two, which is exact in IEEE 754, so every
    // sum, product and quotient scales exactly and the assertion is
    // bit-exact (NS-19).
    #[test]
    fn rolling_beta_scales_exactly_with_the_asset(
        asset in prop::collection::vec(-FINITE_BOUND..FINITE_BOUND, 2..40),
        benchmark in prop::collection::vec(-FINITE_BOUND..FINITE_BOUND, 2..40),
        window in 2usize..20,
        k in prop::sample::select(vec![0.125f64, 0.25, 0.5, 2.0, 4.0, 8.0]),
    ) {
        prop_assume!(window <= asset.len().min(benchmark.len()));
        let scaled: Vec<f64> = asset.iter().map(|a| a * k).collect();
        let base = rolling_beta(&asset, &benchmark, window);
        let rescaled = rolling_beta(&scaled, &benchmark, window);
        prop_assert_eq!(base.len(), rescaled.len());
        for (b, s) in base.iter().zip(&rescaled) {
            prop_assert_eq!(*s, k * b);
        }
    }

    // Cornish-Fisher VaR/ES: both are affine in the return scale, so a
    // positive rescale multiplies them by the same factor. The shape
    // moments are ratios and are scale-free in exact arithmetic; the
    // dispersion precondition keeps them numerically determined
    // (a near-constant sample loses the shape to cancellation).
    #[test]
    fn tail_var_scales_with_returns(
        returns in prop::collection::vec(-10.0..10.0f64, 1..40),
        k in 1e-3..1e3f64,
    ) {
        let base = cornish_fisher_var(&returns, 0.95).expect("non-empty");
        prop_assume!(base.sigma > 1e-2 * (1.0 + base.mean.abs()));
        let scaled: Vec<f64> = returns.iter().map(|r| r * k).collect();
        let rescaled = cornish_fisher_var(&scaled, 0.95).expect("non-empty");
        for (b, s) in [(base.var, rescaled.var), (base.es, rescaled.es)] {
            let expected = k * b;
            prop_assert!(
                (s - expected).abs() <= 1e-9 + 1e-9 * expected.abs(),
                "{s} vs {expected} (k {k})"
            );
        }
    }

    // Omega is non-increasing in the threshold: the gain sum only
    // shrinks and the loss sum only grows, and every IEEE operation
    // involved (subtraction, max, addition, division, the saturation
    // clamp) is monotone. The assertion is therefore exact.
    #[test]
    fn omega_is_non_increasing_in_the_threshold(
        returns in prop::collection::vec(-FINITE_BOUND..FINITE_BOUND, 1..40),
        base in -FINITE_BOUND..FINITE_BOUND,
        step in 0.0..10.0f64,
    ) {
        let thresholds: Vec<f64> = (0..11).map(|i| base + step * i as f64).collect();
        let surface = omega_surface(&returns, &thresholds);
        prop_assert_eq!(surface.len(), thresholds.len());
        for pair in surface.windows(2) {
            prop_assert!(
                pair[1].1 <= pair[0].1,
                "omega rose from {:?} to {:?}",
                pair[0],
                pair[1]
            );
        }
    }

    // Power-of-two rescale of both the sample and the threshold leaves
    // omega unchanged: every product, difference, sum and quotient is
    // an exact power-of-two rescale, so the assertion is bit-exact
    // (NS-19).
    #[test]
    fn omega_scales_exactly_with_power_of_two(
        returns in prop::collection::vec(-FINITE_BOUND..FINITE_BOUND, 1..40),
        threshold in -FINITE_BOUND..FINITE_BOUND,
        k in prop::sample::select(vec![2.0f64, 4.0, 8.0]),
    ) {
        let scaled: Vec<f64> = returns.iter().map(|r| r * k).collect();
        prop_assert_eq!(omega(&returns, threshold), omega(&scaled, k * threshold));
    }

    // Zero-denominator resilience (L-1): a finite non-empty sample
    // always yields a finite value, never an infinity. An all-gains
    // sample returns the documented saturation and an all-losses
    // sample returns 0.
    #[test]
    fn omega_zero_denominator_resilience(
        returns in prop::collection::vec(-FINITE_BOUND..FINITE_BOUND, 1..40),
        threshold in -FINITE_BOUND..FINITE_BOUND,
    ) {
        let out = omega(&returns, threshold);
        prop_assert!(out.is_finite(), "finite input produced {out}");
        let all_gains: Vec<f64> = returns.iter().map(|r| threshold + 1.0 + r.abs()).collect();
        prop_assert_eq!(omega(&all_gains, threshold), OMEGA_SATURATED);
        let all_losses: Vec<f64> = returns.iter().map(|r| threshold - 1.0 - r.abs()).collect();
        prop_assert_eq!(omega(&all_losses, threshold), 0.0);
    }

    // A-07: arbitrary f64 loadings (NaN, infinities, any arity) must not
    // panic; non-finite ones must be rejected, never classified (NS-23).
    #[test]
    fn stylebox_never_panics_and_rejects_non_finite(
        loadings in f64_series(),
        pairs in prop::collection::vec(
            (prop::num::f64::ANY, prop::num::f64::ANY),
            0..40,
        ),
    ) {
        let out = stylebox_from_loadings(&loadings);
        let any_non_finite = loadings.iter().any(|x| !x.is_finite());
        let arity_ok = loadings.len() == analytics_kit::stylebox::LOADING_ARITY;
        if any_non_finite || !arity_ok {
            prop_assert!(out.is_err(), "accepted {:?}", loadings);
        } else {
            prop_assert!(out.is_ok(), "rejected finite {:?}", loadings);
        }
        let cells = style_cells(&pairs);
        if pairs.iter().any(|&(s, h)| !s.is_finite() || !h.is_finite()) {
            prop_assert!(cells.is_err());
        } else {
            prop_assert_eq!(cells.expect("finite").len(), pairs.len());
        }
    }

    // The set placement is permutation-equivariant: permuting the fund
    // set permutes the cells and changes none of them.
    #[test]
    fn style_cells_is_permutation_equivariant(
        pairs in prop::collection::vec(
            (-FINITE_BOUND..FINITE_BOUND, -FINITE_BOUND..FINITE_BOUND),
            0..40,
        ),
        keys in prop::collection::vec(prop::num::u32::ANY, 0..40),
    ) {
        let n = pairs.len().min(keys.len());
        let pairs = &pairs[..n];
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by_key(|&i| keys[i]);
        let permuted: Vec<(f64, f64)> = order.iter().map(|&i| pairs[i]).collect();
        let base = style_cells(pairs).expect("finite");
        let reordered = style_cells(&permuted).expect("finite");
        for (j, &i) in order.iter().enumerate() {
            prop_assert_eq!(reordered[j], base[i]);
        }
    }

    // Threshold monotonicity: raising the HML loading never moves the
    // value bucket toward Growth (Growth = 2 is the low end).
    #[test]
    fn stylebox_value_axis_never_moves_toward_growth(
        market in -FINITE_BOUND..FINITE_BOUND,
        size in -FINITE_BOUND..FINITE_BOUND,
        a in -FINITE_BOUND..FINITE_BOUND,
        b in -FINITE_BOUND..FINITE_BOUND,
        threshold in 0.0..1.0f64,
    ) {
        let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
        let lo_box = classify_with_threshold(&Loadings::new(market, size, lo).expect("finite"), threshold)
            .expect("valid threshold");
        let hi_box = classify_with_threshold(&Loadings::new(market, size, hi).expect("finite"), threshold)
            .expect("valid threshold");
        prop_assert!(
            hi_box.style.bucket() <= lo_box.style.bucket(),
            "HML {} -> {} moved {:?} -> {:?}",
            lo, hi, lo_box.style, hi_box.style
        );
    }

    // Same on the size axis: raising the SMB loading never moves the
    // size bucket toward Large (Large = 2 is the low end).
    #[test]
    fn stylebox_size_axis_never_moves_toward_large(
        market in -FINITE_BOUND..FINITE_BOUND,
        value in -FINITE_BOUND..FINITE_BOUND,
        a in -FINITE_BOUND..FINITE_BOUND,
        b in -FINITE_BOUND..FINITE_BOUND,
        threshold in 0.0..1.0f64,
    ) {
        let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
        let lo_box = classify_with_threshold(&Loadings::new(market, lo, value).expect("finite"), threshold)
            .expect("valid threshold");
        let hi_box = classify_with_threshold(&Loadings::new(market, hi, value).expect("finite"), threshold)
            .expect("valid threshold");
        prop_assert!(
            hi_box.size.bucket() <= lo_box.size.bucket(),
            "SMB {} -> {} moved {:?} -> {:?}",
            lo, hi, lo_box.size, hi_box.size
        );
    }

    // The score is a total order: antisymmetric, transitive, and
    // `Equal` exactly on bit-identical axes (total_cmp semantics).
    #[test]
    fn style_score_is_a_total_order(
        triples in prop::collection::vec(
            (-FINITE_BOUND..FINITE_BOUND, -FINITE_BOUND..FINITE_BOUND, -FINITE_BOUND..FINITE_BOUND),
            1..8,
        ),
    ) {
        let scores: Vec<StyleScore> = triples
            .iter()
            .map(|&(m, s, v)| style_score(&Loadings::new(m, s, v).expect("finite")))
            .collect();
        for a in &scores {
            prop_assert_eq!(a.cmp(a), core::cmp::Ordering::Equal);
            for b in &scores {
                prop_assert_eq!(a.cmp(b), b.cmp(a).reverse());
                prop_assert_eq!(a.partial_cmp(b), Some(a.cmp(b)));
                if a.cmp(b) == core::cmp::Ordering::Equal {
                    prop_assert_eq!(a.size.to_bits(), b.size.to_bits());
                    prop_assert_eq!(a.value.to_bits(), b.value.to_bits());
                }
            }
        }
        for a in &scores {
            for b in &scores {
                for c in &scores {
                    if a.cmp(b) != core::cmp::Ordering::Greater
                        && b.cmp(c) != core::cmp::Ordering::Greater
                    {
                        prop_assert!(a.cmp(c) != core::cmp::Ordering::Greater);
                    }
                }
            }
        }
    }
}

// Determinism through the canonical JSON serializer: the same loadings
// twice produce byte-identical canonical output.
#[cfg(feature = "json")]
mod canonical_determinism {
    use super::*;
    use analytics_kit::widget::canonical;

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(256))]

        #[test]
        fn stylebox_is_deterministic_and_canonical(
            market in -FINITE_BOUND..FINITE_BOUND,
            size in -FINITE_BOUND..FINITE_BOUND,
            value in -FINITE_BOUND..FINITE_BOUND,
        ) {
            let loadings = Loadings::new(market, size, value).expect("finite");
            let first = classify(&loadings);
            let second = classify(&loadings);
            prop_assert_eq!(first, second);
            let bytes = |b: analytics_kit::stylebox::StyleBox| {
                let value = serde_json::json!({
                    "cell": b.cell(),
                    "name": b.name(),
                    "size": b.size.label(),
                    "style": b.style.label(),
                });
                serde_json::to_string(&canonical(&value)).expect("serialize")
            };
            prop_assert_eq!(bytes(first), bytes(second));
            prop_assert_eq!(style_score(&loadings), style_score(&loadings));
        }
    }
}

// A-09 Brinson-Fachler attribution. Weights are normalised shares in the
// properties that assert the identity, so both weight vectors sum to the
// same total and the residual is floating-point noise only.
proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]

    // The arithmetic identity: allocation + selection + interaction =
    // active return, within the documented combined tolerance (NS-20).
    #[test]
    fn brinson_effects_sum_to_active_return(
        weights in prop::collection::vec(0.01..1.0f64, 1..24),
        benchmark_weights in prop::collection::vec(0.01..1.0f64, 1..24),
        returns in prop::collection::vec(-0.5..0.5f64, 1..24),
        benchmark_returns in prop::collection::vec(-0.5..0.5f64, 1..24),
    ) {
        let n = weights
            .len()
            .min(benchmark_weights.len())
            .min(returns.len())
            .min(benchmark_returns.len());
        let wp = normalize_shares(&weights[..n]);
        let wb = normalize_shares(&benchmark_weights[..n]);
        let b = brinson(&wp, &wb, &returns[..n], &benchmark_returns[..n]).expect("finite");
        let bound = IDENTITY_ATOL + IDENTITY_RTOL * b.total_active.abs();
        prop_assert!(
            b.identity_residual().abs() <= bound,
            "residual {} exceeds bound {} ({b:?})",
            b.identity_residual(),
            bound
        );
        prop_assert!(b.identity_holds());
    }

    // Single-sector degenerate case: with one sector at 100% on both
    // sides the allocation and interaction terms are exactly zero and
    // selection is the whole active return.
    #[test]
    fn brinson_single_sector_has_zero_allocation(
        rp in -1.0..1.0f64,
        rb in -1.0..1.0f64,
    ) {
        let b = brinson(&[1.0], &[1.0], &[rp], &[rb]).expect("finite");
        // Exact invariants: both terms are products with a zero factor.
        prop_assert_eq!(b.allocation, 0.0);
        prop_assert_eq!(b.interaction, 0.0);
        prop_assert_eq!(b.selection, rp - rb);
        prop_assert_eq!(b.total_active, rp - rb);
        prop_assert!(b.identity_holds());
    }

    // Sector order does not change the totals. Only the summation order
    // changes, so the comparison uses the documented tolerance.
    #[test]
    fn brinson_is_permutation_invariant(
        weights in prop::collection::vec(0.01..1.0f64, 1..24),
        benchmark_weights in prop::collection::vec(0.01..1.0f64, 1..24),
        returns in prop::collection::vec(-0.5..0.5f64, 1..24),
        benchmark_returns in prop::collection::vec(-0.5..0.5f64, 1..24),
    ) {
        let n = weights
            .len()
            .min(benchmark_weights.len())
            .min(returns.len())
            .min(benchmark_returns.len());
        let wp = normalize_shares(&weights[..n]);
        let wb = normalize_shares(&benchmark_weights[..n]);
        let rp = &returns[..n];
        let rb = &benchmark_returns[..n];
        let base = brinson(&wp, &wb, rp, rb).expect("finite");
        let mut wp_rev = wp.clone();
        wp_rev.reverse();
        let mut wb_rev = wb.clone();
        wb_rev.reverse();
        let mut rp_rev = rp.to_vec();
        rp_rev.reverse();
        let mut rb_rev = rb.to_vec();
        rb_rev.reverse();
        let permuted = brinson(&wp_rev, &wb_rev, &rp_rev, &rb_rev).expect("finite");
        let pairs = [
            (base.allocation, permuted.allocation),
            (base.selection, permuted.selection),
            (base.interaction, permuted.interaction),
            (base.total_active, permuted.total_active),
        ];
        for (a, b) in pairs {
            prop_assert!((a - b).abs() <= 1e-12 + 1e-12 * b.abs(), "{a} vs {b}");
        }
    }

    // The boundary policy is exact: length mismatch first, then
    // non-finite inputs, otherwise success (NS-23).
    #[test]
    fn brinson_accepts_exactly_the_finite_aligned_inputs(
        pw in prop::collection::vec(prop::num::f64::ANY, 0..8),
        bw in prop::collection::vec(prop::num::f64::ANY, 0..8),
        pr in prop::collection::vec(prop::num::f64::ANY, 0..8),
        br in prop::collection::vec(prop::num::f64::ANY, 0..8),
    ) {
        let out = brinson(&pw, &bw, &pr, &br);
        if pw.len() != bw.len() || bw.len() != pr.len() || pr.len() != br.len() {
            prop_assert_eq!(out, Err(BrinsonError::LengthMismatch));
        } else if pw
            .iter()
            .chain(&bw)
            .chain(&pr)
            .chain(&br)
            .any(|x| !x.is_finite())
        {
            prop_assert_eq!(out, Err(BrinsonError::NonFinite));
        } else {
            prop_assert!(out.is_ok(), "{out:?}");
        }
    }
}

// WS-D batch 3: the two new analytics functions, beyond the contract.
proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]

    // Historical VaR is a quantile of the observed returns: it never
    // extrapolates outside the sample support (NS-11 confinement).
    #[test]
    fn historical_var_stays_within_the_sample_support(
        returns in prop::collection::vec(-1.0..1.0f64, 1..40),
        confidence in 0.0..1.0f64,
    ) {
        let var = historical_var(&returns, confidence).expect("non-empty");
        let min = returns.iter().copied().fold(f64::INFINITY, f64::min);
        let max = returns.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        prop_assert!(var >= -max - 1e-12, "{var} below {}", -max);
        prop_assert!(var <= -min + 1e-12, "{var} above {}", -min);
    }

    // A higher confidence selects a deeper tail: the loss is
    // non-decreasing in the confidence.
    #[test]
    fn historical_var_is_non_decreasing_in_confidence(
        returns in prop::collection::vec(-1.0..1.0f64, 1..40),
        c1 in 0.0..1.0f64,
        c2 in 0.0..1.0f64,
    ) {
        let (lo, hi) = if c1 <= c2 { (c1, c2) } else { (c2, c1) };
        let v_lo = historical_var(&returns, lo).expect("non-empty");
        let v_hi = historical_var(&returns, hi).expect("non-empty");
        prop_assert!(v_hi >= v_lo - 1e-12, "{v_hi} < {v_lo} at {hi} vs {lo}");
    }

    // The heatmap is exactly the stack of the single-asset rows.
    #[test]
    fn rolling_heatmap_rows_match_single_asset_betas(
        assets in prop::collection::vec(prop::collection::vec(-10.0..10.0f64, 0..30), 0..4),
        benchmark in prop::collection::vec(-10.0..10.0f64, 0..30),
        window in 0usize..12,
    ) {
        let refs: Vec<&[f64]> = assets.iter().map(Vec::as_slice).collect();
        let heatmap = rolling_beta_heatmap(&refs, &benchmark, window);
        prop_assert_eq!(heatmap.len(), assets.len());
        for (row, asset) in heatmap.iter().zip(&assets) {
            prop_assert_eq!(row, &rolling_beta(asset, &benchmark, window));
        }
    }
}
