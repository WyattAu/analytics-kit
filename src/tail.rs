//! Tail-risk analytics (A-05): Cornish-Fisher expansion VaR and expected
//! shortfall, historical (empirical) VaR, and the inverse standard-normal
//! quantile (Acklam).
//!
//! ## Cornish-Fisher VaR
//!
//! For confidence `c` and tail mass `alpha = 1 - c`, the loss quantile is
//!
//! ```text
//! VaR = -(mean + sigma * z_cf)
//! z_cf = z + (z^2 - 1) S / 6 + (z^3 - 3 z) K / 24 - (2 z^3 - 5 z) S^2 / 36
//! ```
//!
//! with `z = probit(alpha)`, `S` the sample skewness (`g1`), and `K` the
//! sample excess kurtosis (`g2`). The expansion adjusts the normal
//! quantile for the observed shape; with `S = K = 0` it reduces to the
//! normal quantile exactly.
//!
//! Source: E. A. Cornish and R. A. Fisher, "The Essentials of Frequency
//! Curves" (1938); the four-term form above is the standard statement
//! used for VaR, e.g. in P. Jorion, *Value at Risk* (3rd ed.). The sign
//! convention is the crate's: a **positive VaR is a loss** (the adjusted
//! quantile sits below zero); a negative VaR means the mean dominates
//! the tail and the quantile is a gain.
//!
//! ## Expected shortfall
//!
//! ES is the average of the approximate quantile over the worst
//! `alpha` mass:
//!
//! ```text
//! ES = -(mean + sigma * ES_z),  ES_z = (1/alpha) * integral_0^alpha q_cf(u) du
//! ```
//!
//! integrated in z-space, `integral q_cf(z) phi(z) dz` from
//! `z_alpha - 12` to `z_alpha`, by composite Simpson with 1024
//! intervals (the truncated normal mass is below `1e-30`). The
//! Cornish-Fisher expansion is a quantile approximation and need not be
//! monotone for extreme shape; ES averages the approximation as
//! defined, it does not repair it. Positive ES is a loss, and
//! `ES >= VaR` whenever the approximate quantile is monotone.
//!
//! ## Edge policy (zero-denominator resilience)
//!
//! - empty series: [`VarError::Empty`].
//! - fewer than [`MIN_SHAPE_SAMPLES`] observations: the shape moments
//!   are not estimated, `S = K = 0`, and the result is the normal
//!   quantile with the sample mean and standard deviation.
//! - zero variance (every observation equal, or one observation): same
//!   fallback, `S = K = 0`; `VaR = ES = -mean` because the sigma term is
//!   zero-weighted. The shape ratios `m3 / m2^1.5` and `m4 / m2^2` are
//!   never evaluated at `m2 = 0`.
//! - `confidence` outside `(0, 1)`: not clamped (NS-11); `probit`
//!   returns an infinity at the boundary and the derived fields are
//!   non-finite. Callers validate the confidence.
//!
//! ## NaN policy (NS-23)
//!
//! Non-finite observations are the caller's boundary responsibility:
//! they are not silently replaced. A NaN or infinity in the series
//! propagates through the moments into the VaR and ES fields (IEEE 754),
//! exactly as [`crate::rolling`] documents.
//!
//! ## Tolerance (NS-20, NS-21)
//!
//! Results are `f64`; a caller comparing them uses the combined form
//! `|actual - expected| <= TAIL_ATOL + TAIL_RTOL * |expected|`. The
//! tolerance is set by the precision of the input computation, not
//! fitted to observed error: `probit` carries ~`1e-9` relative error
//! (Acklam's published bound), the Cornish-Fisher derivative with
//! respect to `z` amplifies it by at most a small factor (about 6 for a
//! kurtosis of 9 at 99%), and the ES quadrature is fourth-order with a
//! step of ~`0.012`. `TAIL_ATOL` covers the amplified `z_cf` error;
//! `TAIL_RTOL` covers the relative rounding of the moments.

/// Minimum observations for the shape moments: skewness needs three
/// points and excess kurtosis four. Below four the shape is not
/// estimated (`S = K = 0`, normal fallback).
pub const MIN_SHAPE_SAMPLES: usize = 4;

/// Absolute component of the combined comparison tolerance (NS-20).
///
/// Justified by the `probit` relative error (~`1e-9`) amplified by the
/// Cornish-Fisher derivative (NS-21), not by the observed error of this
/// implementation.
pub const TAIL_ATOL: f64 = 1e-7;

/// Relative component of the combined comparison tolerance (NS-20).
pub const TAIL_RTOL: f64 = 1e-9;

/// Composite-Simpson intervals for the ES integral (must be even).
const ES_INTERVALS: usize = 1024;

/// How far below `z_alpha` the ES integral starts. The normal mass
/// beyond this is below `1e-30`.
const ES_DEPTH: f64 = 12.0;

/// Inverse standard normal CDF (Acklam's rational approximation,
/// ~1.15e-9 relative precision).
#[must_use]
pub fn probit(p: f64) -> f64 {
    const A: [f64; 6] = [
        -3.969683028665376e+01,
        2.209460984852098e+02,
        -2.759285104469687e+02,
        1.383_577_518_672_69e2,
        -3.066479806614716e+01,
        2.506628277459239e+00,
    ];
    const B: [f64; 5] = [
        -5.447609879822406e+01,
        1.615858368580409e+02,
        -1.556989798598866e+02,
        6.680131188771972e+01,
        -1.328068155288572e+01,
    ];
    const C: [f64; 6] = [
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e+00,
        -2.549732539343734e+00,
        4.374664141464968e+00,
        2.938163982698783e+00,
    ];
    const D: [f64; 4] = [
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e+00,
        3.754408661907416e+00,
    ];

    if p <= 0.0 {
        return f64::NEG_INFINITY;
    }
    if p >= 1.0 {
        return f64::INFINITY;
    }
    let p_low = 0.02425;
    if p < p_low {
        let q = crate::fm::sqrt(-2.0 * crate::fm::ln(p));
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= 1.0 - p_low {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = crate::fm::sqrt(-2.0 * crate::fm::ln(1.0 - p));
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    }
}

/// Mean, standard deviation, sample skewness (`g1`), and sample excess
/// kurtosis (`g2`) under the module's edge policy.
///
/// Population moment ratios `m3/m2^1.5` and `m4/m2^2 - 3`; for fewer
/// than [`MIN_SHAPE_SAMPLES`] observations or zero variance the shape
/// is `0.0` (see the module docs). An empty slice yields NaN.
fn moments(returns: &[f64]) -> (f64, f64, f64, f64) {
    if returns.is_empty() {
        return (f64::NAN, f64::NAN, f64::NAN, f64::NAN);
    }
    // Exactly constant series: zero variance by construction. The
    // check is exact equality against the first observation, because
    // the moment route can leave a rounding residue in `m2` (a mean
    // computed as `sum / n` is not bit-identical to the observations
    // even when they are all equal). Non-finite constants are excluded:
    // they must propagate, not be smoothed.
    let first = returns[0];
    if first.is_finite() && returns.iter().all(|&x| x == first) {
        return (first, 0.0, 0.0, 0.0);
    }
    let n = returns.len() as f64;
    let mean = returns.iter().sum::<f64>() / n;
    let mut m2 = 0.0;
    let mut m3 = 0.0;
    let mut m4 = 0.0;
    for &x in returns {
        let d = x - mean;
        m2 += d * d;
        m3 += d * d * d;
        m4 += d * d * d * d;
    }
    let m2 = m2 / n;
    let m3 = m3 / n;
    let m4 = m4 / n;
    let sigma = crate::fm::sqrt(m2);
    if returns.len() < MIN_SHAPE_SAMPLES || m2 == 0.0 {
        return (mean, sigma, 0.0, 0.0);
    }
    (
        mean,
        sigma,
        m3 / crate::fm::powf(m2, 1.5),
        m4 / (m2 * m2) - 3.0,
    )
}

/// Sample skewness (`g1`) and excess kurtosis (`g2`): population moment
/// ratios `m3/m2^1.5` and `m4/m2^2 - 3`.
///
/// Zero variance (or fewer than [`MIN_SHAPE_SAMPLES`] observations)
/// yields `(0.0, 0.0)`; an empty slice yields `(NaN, NaN)`. Non-finite
/// observations propagate (NS-23).
#[must_use]
pub fn sample_skew_kurtosis(returns: &[f64]) -> (f64, f64) {
    let (_, _, skew, kurt) = moments(returns);
    (skew, kurt)
}

/// The Cornish-Fisher quantile adjustment `z_cf` for standardized `z`.
fn cf_quantile(z: f64, skew: f64, kurt: f64) -> f64 {
    z + (z * z - 1.0) * skew / 6.0 + (z * z * z - 3.0 * z) * kurt / 24.0
        - (2.0 * z * z * z - 5.0 * z) * skew * skew / 36.0
}

/// Standard normal density.
fn normal_pdf(z: f64) -> f64 {
    crate::fm::exp(-0.5 * z * z) / crate::fm::sqrt(2.0 * core::f64::consts::PI)
}

/// Tail average of the Cornish-Fisher quantile,
/// `(1/alpha) * integral_0^alpha q_cf(u) du`, by composite Simpson in
/// z-space. NaN when `probit(alpha)` is not finite.
fn cf_es_z(skew: f64, kurt: f64, alpha: f64) -> f64 {
    let z_alpha = probit(alpha);
    if !z_alpha.is_finite() {
        return f64::NAN;
    }
    let lo = z_alpha - ES_DEPTH;
    let h = (z_alpha - lo) / ES_INTERVALS as f64;
    let mut sum = 0.0;
    for i in 0..=ES_INTERVALS {
        let z = lo + i as f64 * h;
        let weight = if i == 0 || i == ES_INTERVALS {
            1.0
        } else if i % 2 == 0 {
            2.0
        } else {
            4.0
        };
        sum += weight * cf_quantile(z, skew, kurt) * normal_pdf(z);
    }
    sum * h / 3.0 / alpha
}

/// One sample moment set plus the derived Cornish-Fisher VaR and ES.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "json", derive(serde::Serialize, serde::Deserialize))]
pub struct CornishFisherVar {
    pub mean: f64,
    pub sigma: f64,
    pub skew: f64,
    pub excess_kurtosis: f64,
    pub z: f64,
    pub z_cf: f64,
    /// `-(mean + sigma * z_cf)`. Positive = loss.
    pub var: f64,
    /// `-(mean + sigma * ES_z)`. Positive = loss; see the module docs
    /// for the estimator.
    pub es: f64,
}

/// Cornish-Fisher VaR error variants.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VarError {
    /// The return series is empty.
    Empty,
}

pub type VarResult<T> = core::result::Result<T, VarError>;

/// Cornish-Fisher adjusted VaR and ES over a return series.
///
/// See the [module documentation](self) for the expansion, the edge
/// policy, the NaN policy, and the comparison tolerance.
///
/// # Errors
/// Returns [`VarError::Empty`] for an empty series; a constant series
/// yields `var = es = -mean`, never an error.
pub fn cornish_fisher_var(returns: &[f64], confidence: f64) -> VarResult<CornishFisherVar> {
    if returns.is_empty() {
        return Err(VarError::Empty);
    }
    let (mean, sigma, skew, kurt) = moments(returns);
    let alpha = 1.0 - confidence;
    let z = probit(alpha);
    let z_cf = cf_quantile(z, skew, kurt);
    let es_z = cf_es_z(skew, kurt, alpha);
    Ok(CornishFisherVar {
        mean,
        sigma,
        skew,
        excess_kurtosis: kurt,
        z,
        z_cf,
        var: -(mean + sigma * z_cf),
        es: -(mean + sigma * es_z),
    })
}

/// Historical (empirical) VaR at `confidence`: the loss at the sample
/// quantile of the observed returns.
///
/// With `alpha = 1 - confidence`, the quantile is the linear
/// interpolation of the order statistics at rank `alpha * (n - 1)`
/// (the numpy default `linear` method), and `VaR = -quantile`: positive
/// = loss, the same convention as [`cornish_fisher_var`]. No moment is
/// estimated; the estimate is exactly one order statistic or one
/// interpolation between two neighbours.
///
/// ## Edge policy (zero-denominator resilience)
///
/// - empty series: [`VarError::Empty`].
/// - `confidence` outside `(0, 1)`: not clamped (NS-11), but the rank is
///   confined to the sample support `[0, n - 1]`: the estimate never
///   extrapolates beyond an observed return, so `confidence >= 1`
///   returns the negative of the minimum return and `confidence <= 0`
///   the negative of the maximum. A NaN confidence yields a NaN
///   estimate for `n >= 2`; with a single observation the rank is
///   identically 0 and the estimate is that observation's negation.
///
/// ## NaN policy (NS-23)
///
/// Non-finite observations are the caller's boundary responsibility:
/// they are not replaced. The sort is [`f64::total_cmp`] (IEEE 754
/// totalOrder), so the ordering is deterministic over every bit
/// pattern, and a NaN order statistic propagates into the estimate.
///
/// # Errors
/// Returns [`VarError::Empty`] for an empty series.
pub fn historical_var(returns: &[f64], confidence: f64) -> VarResult<f64> {
    if returns.is_empty() {
        return Err(VarError::Empty);
    }
    let mut sorted = returns.to_vec();
    sorted.sort_by(f64::total_cmp);
    let max_rank = (sorted.len() - 1) as f64;
    let rank = ((1.0 - confidence) * max_rank).clamp(0.0, max_rank);
    // The rank is clamped non-negative, so truncation is the floor
    // (core has no `f64::floor`; a NaN rank truncates to 0 with a NaN
    // fraction, which propagates as documented).
    let index = rank as usize;
    let frac = rank - index as f64;
    let quantile = if index + 1 < sorted.len() {
        sorted[index] + frac * (sorted[index + 1] - sorted[index])
    } else {
        sorted[index]
    };
    Ok(-quantile)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_series_is_an_error_and_shape_is_nan() {
        assert_eq!(cornish_fisher_var(&[], 0.95), Err(VarError::Empty));
        let (skew, kurt) = sample_skew_kurtosis(&[]);
        assert!(skew.is_nan() && kurt.is_nan());
    }

    #[test]
    fn constant_series_has_zero_shape_not_nan() {
        let returns = [0.01; 20];
        let out = cornish_fisher_var(&returns, 0.95).expect("non-empty");
        assert_eq!(out.mean, 0.01);
        assert_eq!(out.sigma, 0.0);
        assert_eq!((out.skew, out.excess_kurtosis), (0.0, 0.0));
        assert_eq!((out.var, out.es), (-0.01, -0.01));
        assert_eq!(sample_skew_kurtosis(&returns), (0.0, 0.0));
    }

    #[test]
    fn few_samples_fall_back_to_the_normal_quantile() {
        let out = cornish_fisher_var(&[-0.02, 0.01, 0.03], 0.95).expect("non-empty");
        assert_eq!((out.skew, out.excess_kurtosis), (0.0, 0.0));
        assert_eq!(out.z_cf, out.z);
        // With the normal fallback the ES tail average is below the
        // quantile, so the loss ES exceeds the loss VaR.
        assert!(out.es > out.var);
        assert_eq!(sample_skew_kurtosis(&[0.005]), (0.0, 0.0));
    }

    #[test]
    fn nan_propagates_instead_of_panicking() {
        let out = cornish_fisher_var(&[0.01, f64::NAN, -0.02], 0.95).expect("non-empty");
        assert!(out.mean.is_nan());
        assert!(out.sigma.is_nan());
        assert!(out.var.is_nan());
        assert!(out.es.is_nan());
    }

    #[test]
    fn probit_boundaries_are_infinite() {
        assert_eq!(probit(0.0), f64::NEG_INFINITY);
        assert_eq!(probit(1.0), f64::INFINITY);
        assert_eq!(probit(0.5), 0.0);
    }

    #[test]
    fn confidence_outside_the_open_unit_interval_is_not_clamped() {
        for confidence in [0.0, 1.0, -1.0, 2.0, f64::NAN] {
            let out = cornish_fisher_var(&[0.01, -0.02, 0.03, 0.0], confidence).expect("non-empty");
            assert!(
                !out.z.is_finite(),
                "confidence {confidence} produced {}",
                out.z
            );
        }
    }

    #[test]
    fn historical_var_interpolates_order_statistics() {
        // n = 5: rank at 95% is 0.05 * 4 = 0.2, between -0.02 and -0.01.
        let var = historical_var(&[-0.02, 0.01, 0.03, -0.01, 0.005], 0.95).expect("non-empty");
        assert!((var - 0.018).abs() < 1e-15, "{var}");
    }

    #[test]
    fn historical_var_edges() {
        assert_eq!(historical_var(&[], 0.95), Err(VarError::Empty));
        // A single observation is its own negation for every confidence.
        assert_eq!(historical_var(&[0.01], 0.95), Ok(-0.01));
        // Outside (0, 1) the rank is confined to the sample support.
        assert_eq!(historical_var(&[-0.02, 0.03], 0.0), Ok(-0.03));
        assert_eq!(historical_var(&[-0.02, 0.03], 1.0), Ok(0.02));
        // A NaN confidence propagates for n >= 2.
        assert!(historical_var(&[-0.02, 0.03], f64::NAN)
            .expect("non-empty")
            .is_nan());
        // A NaN order statistic propagates (total_cmp sorts it last).
        assert!(historical_var(&[0.01, f64::NAN], 0.5)
            .expect("non-empty")
            .is_nan());
    }
}
