//! Tail-risk analytics (A-05): Cornish-Fisher expansion VaR and the
//! inverse standard-normal quantile (Acklam's algorithm, ~1e-9).
//!
//! Convention: for confidence `c`, the loss quantile is
//! `VaR = -(mean + sigma * z_cf)` where `z = probit(1 - c)` and
//! `z_cf = z + (z^2-1)S/6 + (z^3-3z)K/24 - (2z^3-5z)S^2/36` with `S`
//! the sample skewness and `K` the sample excess kurtosis. A positive
//! VaR means the adjusted quantile sits above zero (mean dominates).
//!
//! `probit` precision is ~1e-9 absolute (no refinement pass in
//! no_std; erf is not available without libm).

use alloc::vec::Vec;

/// Inverse standard normal CDF (Acklam's rational approximation,
/// ~1.15e-9 relative precision).
#[must_use]
pub fn probit(p: f64) -> f64 {
    const A: [f64; 6] = [
        -3.969683028665376e+01,
        2.209460984852098e+02,
        -2.759285104469687e+02,
        1.383577518672690e+02,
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

/// Sample skewness (g1) and excess kurtosis (g2): population moment
/// ratios `m3/m2^1.5` and `m4/m2^2 - 3`.
#[must_use]
pub fn sample_skew_kurtosis(returns: &[f64]) -> (f64, f64) {
    let n = returns.len() as f64;
    let m = returns.iter().sum::<f64>() / n;
    let mut m2 = 0.0;
    let mut m3 = 0.0;
    let mut m4 = 0.0;
    for &x in returns {
        let d = x - m;
        m2 += d * d;
        m3 += d * d * d;
        m4 += d * d * d * d;
    }
    m2 /= n;
    m3 /= n;
    m4 /= n;
    (m3 / crate::fm::powf(m2, 1.5), m4 / (m2 * m2) - 3.0)
}

/// One sample moment set plus the derived Cornish-Fisher VaR.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CornishFisherVar {
    pub mean: f64,
    pub sigma: f64,
    pub skew: f64,
    pub excess_kurtosis: f64,
    pub z: f64,
    pub z_cf: f64,
    /// `-(mean + sigma * z_cf)`. Positive = the adjusted quantile is a
    /// gain (the mean dominates the tail at this confidence).
    pub var: f64,
}

/// Cornish-Fisher adjusted VaR over a return series.
///
/// # Errors
/// Returns [`VarError::Empty`] for an empty series; a zero-sigma
/// series yields `var = -mean` (z_cf term is zero-weighted), never an
/// error.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VarError {
    Empty,
}

pub type VarResult<T> = core::result::Result<T, VarError>;

/// Cornish-Fisher adjusted VaR over a return series.
#[must_use]
pub fn cornish_fisher_var(returns: &[f64], confidence: f64) -> VarResult<CornishFisherVar> {
    if returns.is_empty() {
        return Err(VarError::Empty);
    }
    let n = returns.len() as f64;
    let mean = returns.iter().sum::<f64>() / n;
    let (sigma, skew, kurt) = {
        let mut m2 = 0.0;
        for &x in returns {
            let d = x - mean;
            m2 += d * d;
        }
        let m2 = m2 / n;
        let sd = crate::fm::sqrt(m2);
        let mut m3 = 0.0;
        let mut m4 = 0.0;
        for &x in returns {
            let d = x - mean;
            m3 += d * d * d;
            m4 += d * d * d * d;
        }
        let m3 = m3 / n;
        let m4 = m4 / n;
        (sd, m3 / crate::fm::powf(m2, 1.5), m4 / (m2 * m2) - 3.0)
    };
    let z = probit(1.0 - confidence);
    let z_cf = z + (z * z - 1.0) * skew / 6.0 + (z * z * z - 3.0 * z) * kurt / 24.0
        - (2.0 * z * z * z - 5.0 * z) * skew * skew / 36.0;
    Ok(CornishFisherVar {
        mean,
        sigma,
        skew,
        excess_kurtosis: kurt,
        z,
        z_cf,
        var: -(mean + sigma * z_cf),
    })
}

/// Omega ratio (A-06): gains over losses relative to a threshold.
///
/// `sum(max(R - t, 0)) / sum(max(t - R, 0))`. Infinity when no
/// observation falls below the threshold (losses vanish).
#[must_use]
pub fn omega_ratio(returns: &[f64], threshold: f64) -> f64 {
    let mut gains = 0.0;
    let mut losses = 0.0;
    for &x in returns {
        if x > threshold {
            gains += x - threshold;
        } else {
            losses += threshold - x;
        }
    }
    if losses == 0.0 {
        f64::INFINITY
    } else {
        gains / losses
    }
}

/// Omega across a grid of thresholds (the "surface"). Thresholds at
/// or below the sample minimum produce `INFINITY` points.
#[must_use]
pub fn omega_surface(returns: &[f64], thresholds: &[f64]) -> Vec<f64> {
    thresholds
        .iter()
        .map(|&t| omega_ratio(returns, t))
        .collect()
}
