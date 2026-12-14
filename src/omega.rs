//! Omega ratio surface (A-06): the gain/loss ratio of a return sample
//! above and below a threshold, evaluated across a threshold grid.
//!
//! ## Definition
//!
//! For a return sample `R` and a threshold `t`:
//!
//! ```text
//! omega(t) = sum(max(r - t, 0)) / sum(max(t - r, 0))
//! ```
//!
//! The numerator is the total gain above `t`, the denominator the total
//! loss below it. `omega(t) > 1` means the sample clears the threshold;
//! `omega(t) < 1` means it does not. The surface is the curve over a
//! grid of thresholds. It is **non-increasing** in `t`: raising the
//! threshold can only shrink every gain term and grow every loss term.
//!
//! Source: C. Keating and W. F. Shadwick, "A Universal Performance
//! Measure" (2002); the ratio is the standard definition.
//!
//! ## Zero-denominator policy (L-1)
//!
//! The loss denominator is zero when no observation falls below the
//! threshold. The mathematical ratio is `+infinity`; this crate
//! **refuses to return an infinity** and returns [`OMEGA_SATURATED`]
//! (`f64::MAX`) instead: a finite, documented saturation that still
//! orders correctly against every finite ratio (a monotone clamp). The
//! same saturation applies when a ratio with a positive but tiny loss
//! sum overflows `f64`. When both sums are zero on a non-empty sample
//! (every observation equals the threshold) the ratio is `0/0` and the
//! documented neutral value is `1.0`.
//!
//! ## Edge policy
//!
//! - empty sample: `NaN`. There is no gain and no loss evidence, the
//!   ratio is undefined, and NaN marks it (NS-23). [`omega_surface`]
//!   returns one `(threshold, NaN)` pair per threshold.
//! - all-gains (zero loss denominator): [`OMEGA_SATURATED`].
//! - all-losses (zero gain numerator): `0.0`.
//! - every observation equal to the threshold (0/0): `1.0`.
//! - zero threshold: an ordinary grid point; `omega(R, 0)` is the
//!   total positive return over the total negative return.
//! - threshold `-infinity` / `+infinity`: the ordinary formula applies
//!   ([`OMEGA_SATURATED`] / `0.0` for a finite non-empty sample).
//!
//! ## NaN policy (NS-23)
//!
//! A NaN observation or threshold propagates through the sums and the
//! result is NaN; non-finite inputs are the caller's boundary
//! responsibility and are never silently replaced. Apart from that
//! propagation the only NaN source is the empty sample above.
//!
//! ## Tolerance (NS-20, NS-21)
//!
//! Results are `f64`; a caller comparing them uses the combined form
//! `|actual - expected| <= OMEGA_ATOL + OMEGA_RTOL * |expected|`. The
//! fixture reference sums the same terms in the same order in another
//! language, so the bound covers last-bit differences of the sums and
//! the quotient. It is set by precision, not fitted to observed error:
//! a sample of `n` terms has worst-case relative summation error
//! `n * eps`, about `2e-13` for `n = 1000`, and `OMEGA_RTOL` covers it.
//!
//! ## Scale invariance
//!
//! For a positive power-of-two `k`, `omega(k R, k t) = omega(R, t)`
//! exactly: every product, difference, sum and quotient is an exact
//! power-of-two rescale in IEEE 754, so the comparison is bit-exact
//! (NS-19 permits it).

use alloc::vec::Vec;

/// The documented saturation value for an infinite omega ratio.
///
/// Returned instead of `+infinity` when the loss denominator is zero
/// (all-gains) or when a finite ratio overflows. See the module
/// documentation for the L-1 zero-denominator policy.
pub const OMEGA_SATURATED: f64 = f64::MAX;

/// Absolute component of the combined comparison tolerance (NS-20).
///
/// Justified by the f64 summation error of a 1000-term sample
/// (`n * eps` ~ `2e-13`), not by the observed error of this
/// implementation.
pub const OMEGA_ATOL: f64 = 1e-12;

/// Relative component of the combined comparison tolerance (NS-20).
///
/// Same justification as [`OMEGA_ATOL`].
pub const OMEGA_RTOL: f64 = 1e-12;

/// Omega ratio at one threshold: gains over losses.
///
/// `sum(max(r - t, 0)) / sum(max(t - r, 0))`, with the
/// zero-denominator policy of the [module documentation](self):
/// [`OMEGA_SATURATED`] for an all-gains sample (never `+infinity`),
/// `0.0` for an all-losses sample, `1.0` for a non-empty sample that
/// sits exactly at the threshold, and `NaN` for an empty sample.
///
/// # Examples
/// ```
/// use analytics_kit::omega::omega;
///
/// // one +2% gain against one -1% loss: omega = 2
/// assert_eq!(omega(&[0.02, -0.01], 0.0), 2.0);
/// ```
#[must_use]
pub fn omega(returns: &[f64], threshold: f64) -> f64 {
    if returns.is_empty() {
        return f64::NAN;
    }
    let mut gains = 0.0;
    let mut losses = 0.0;
    for &r in returns {
        let excess = r - threshold;
        if excess > 0.0 {
            gains += excess;
        } else {
            losses -= excess;
        }
    }
    if losses == 0.0 {
        if gains == 0.0 {
            1.0
        } else {
            OMEGA_SATURATED
        }
    } else {
        let ratio = gains / losses;
        if ratio > OMEGA_SATURATED {
            OMEGA_SATURATED
        } else {
            ratio
        }
    }
}

/// Omega surface: [`omega`] at every threshold, as `(threshold, omega)`
/// pairs in the input order (A-06).
///
/// See the [module documentation](self) for the edge policy. An empty
/// sample yields a `NaN` value for every threshold.
///
/// # Examples
/// ```
/// use analytics_kit::omega::omega_surface;
///
/// let surface = omega_surface(&[0.02, -0.01], &[0.0, 0.03]);
/// assert_eq!(surface[0], (0.0, 2.0));
/// assert_eq!(surface[1].1, 0.0); // all losses above 2%
/// ```
#[must_use]
pub fn omega_surface(returns: &[f64], thresholds: &[f64]) -> Vec<(f64, f64)> {
    thresholds.iter().map(|&t| (t, omega(returns, t))).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_sample_is_nan_and_the_surface_is_all_nan() {
        assert!(omega(&[], 0.0).is_nan());
        let surface = omega_surface(&[], &[-0.01, 0.0, 0.01]);
        assert_eq!(surface.len(), 3);
        for (threshold, value) in surface {
            assert!([-0.01, 0.0, 0.01].contains(&threshold));
            assert!(value.is_nan());
        }
    }

    #[test]
    fn all_gains_saturates_and_never_returns_infinity() {
        let out = omega(&[0.01, 0.02, 0.03], 0.0);
        assert_eq!(out, OMEGA_SATURATED);
        assert!(out.is_finite());
        assert!(!out.is_infinite());
    }

    #[test]
    fn all_losses_is_zero() {
        assert_eq!(omega(&[-0.01, -0.02], 0.0), 0.0);
    }

    #[test]
    fn every_observation_at_the_threshold_is_neutral() {
        assert_eq!(omega(&[0.5, 0.5, 0.5], 0.5), 1.0);
    }

    #[test]
    fn balanced_gains_and_losses_is_one() {
        assert_eq!(omega(&[0.02, -0.02], 0.0), 1.0);
    }

    #[test]
    fn zero_threshold_is_an_ordinary_point() {
        // gains 0.03, losses 0.02
        assert_eq!(omega(&[0.01, 0.02, -0.01, -0.01], 0.0), 1.5);
    }

    #[test]
    fn nan_propagates_and_is_never_replaced() {
        assert!(omega(&[f64::NAN, 0.01], 0.0).is_nan());
        assert!(omega(&[0.01], f64::NAN).is_nan());
    }

    #[test]
    fn infinite_inputs_do_not_escape_as_infinity() {
        // +inf gain saturates; -inf loss gives 0; inf vs inf is NaN.
        assert_eq!(omega(&[f64::INFINITY], 0.0), OMEGA_SATURATED);
        assert_eq!(omega(&[f64::NEG_INFINITY], 0.0), 0.0);
        assert!(omega(&[f64::INFINITY], f64::INFINITY).is_nan());
    }

    #[test]
    fn surface_pairs_keep_the_threshold_order() {
        let returns = [0.02, -0.01, 0.0];
        let thresholds = [-0.02, 0.0, 0.02];
        let surface = omega_surface(&returns, &thresholds);
        let got: Vec<f64> = surface.iter().map(|&(t, _)| t).collect();
        assert_eq!(got, thresholds);
        // non-increasing across the grid
        for pair in surface.windows(2) {
            assert!(pair[1].1 <= pair[0].1);
        }
    }
}
