//! Brinson performance attribution (A-09): decompose active return
//! into allocation, selection, and interaction effects.
//!
//! ## Formula variant: Brinson-Fachler
//!
//! This module implements the Brinson-Fachler variant
//! (Brinson & Fachler, "Measuring Non-US Equity Portfolio
//! Performance", *Journal of Portfolio Management* 11(3), 1985), not the
//! earlier Brinson-Hood-Beebower variant ("Determinants of Portfolio
//! Performance", *Financial Analysts Journal* 42(4), 1986). The two
//! differ only in the allocation term:
//!
//! - **Allocation** (Brinson-Fachler):
//!   `Σ (wp_i − wb_i) × (rb_i − Rb)`
//! - **Allocation** (Brinson-Hood-Beebower, not implemented here):
//!   `Σ (wp_i − wb_i) × rb_i`
//! - **Selection**: `Σ wb_i × (rp_i − rb_i)`
//! - **Interaction**: `Σ (wp_i − wb_i) × (rp_i − rb_i)`
//!
//! where `wp`/`wb` are portfolio/benchmark sector weights, `rp`/`rb` the
//! sector returns, and `Rb = Σ wb_i × rb_i` the total benchmark return.
//!
//! Allocation in the Brinson-Fachler form scores an overweight of a
//! sector that beat the *whole benchmark* as positive, rather than
//! merely a sector with a positive return; the sector-term sums of the
//! two variants differ per sector but, for weights that sum to the same
//! total, their total allocation effect is identical.
//!
//! ## Arithmetic identity
//!
//! In real arithmetic, when the two weight vectors sum to the same total
//! (normally 1.0, i.e. fully invested shares):
//!
//! `allocation + selection + interaction = Rp − Rb`
//!
//! In floating point the identity holds within the combined tolerance
//! `IDENTITY_ATOL + IDENTITY_RTOL × |Rp − Rb|` (NUMERIC-STANDARD NS-20,
//! NS-22). The constants are justified by input precision, not by
//! observed error (NS-21): weights and returns are carried at f64
//! precision (about 1e-16 relative), each effect term is a product of
//! two bounded quantities, and at most `n` terms are summed, so the
//! accumulated error for `n` sectors at unit magnitude stays many orders
//! of magnitude below `1e-12`. The tolerance still discriminates a wrong
//! formula, whose residual is O(1) relative to the returns, not
//! O(1e-12) (NS-24). If the weight vectors do not sum to the same total,
//! the residual is exactly `−Rb × (Σwp − Σwb)` in real arithmetic; the
//! identity is a claim about share-consistent weights only.
//!
//! ## Edge policies
//!
//! - **Length mismatch**: the four slices must have equal length,
//!   otherwise [`BrinsonError::LengthMismatch`].
//! - **Sector present on one side only**: sectors are index-aligned by
//!   the caller; a sector held by only one side is represented with
//!   weight `0.0` on the other side. There is no union/join step here:
//!   the caller aligns the sector lists. A zero-weight sector
//!   contributes `0` to selection, and `(wp_i − 0) × (rb_i − Rb)` /
//!   `wp_i × (rp_i − rb_i)` to allocation/interaction.
//! - **Zero benchmark weight** (L-1, zero-denominator resilience): the
//!   formulas contain no division, so a zero (or negative, or tiny)
//!   benchmark weight is well defined; the output is finite for finite
//!   inputs, and a zero-weight sector simply contributes zero selection.
//! - **Zero returns or zero weights**: all effects are exactly `0.0`.
//! - **Empty slices**: all fields are `0.0` (empty sums); the identity
//!   holds trivially.
//! - **NaN and infinity** (NS-23): rejected at the boundary with
//!   [`BrinsonError::NonFinite`]. NaN is never propagated into a
//!   compared value and no infinity is ever returned from finite input.
//! - **Negative weights** (shorts) and returns below `-1.0` are accepted:
//!   attribution is arithmetic on shares, not a domain check.

/// Absolute tolerance for the attribution identity (NS-20).
///
/// See the module documentation for the NS-21 justification: `f64`
/// input precision, at most `n` summed products, far below this bound
/// for the documented sector counts.
pub const IDENTITY_ATOL: f64 = 1e-12;

/// Relative tolerance for the attribution identity (NS-20).
///
/// Paired with [`IDENTITY_ATOL`]; the combined form
/// `|a − b| <= atol + rtol × |b|` covers both near-zero and
/// large-magnitude active returns (NS-22).
pub const IDENTITY_RTOL: f64 = 1e-12;

/// The Brinson-Fachler attribution of active return.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "json", derive(serde::Serialize, serde::Deserialize))]
pub struct Brinson {
    /// Allocation effect: `Σ (wp_i − wb_i) × (rb_i − Rb)`.
    pub allocation: f64,
    /// Selection effect: `Σ wb_i × (rp_i − rb_i)`.
    pub selection: f64,
    /// Interaction effect: `Σ (wp_i − wb_i) × (rp_i − rb_i)`.
    pub interaction: f64,
    /// Active return `Rp − Rb`.
    pub total_active: f64,
    /// Portfolio total return `Rp = Σ wp_i × rp_i`.
    pub portfolio_return: f64,
    /// Benchmark total return `Rb = Σ wb_i × rb_i`.
    pub benchmark_return: f64,
}

impl Brinson {
    /// The sum of the three effects, `allocation + selection + interaction`.
    #[must_use]
    pub fn effects_sum(&self) -> f64 {
        self.allocation + self.selection + self.interaction
    }

    /// The identity residual `effects_sum − total_active` (NS-24: this is
    /// an approximate quantity, compare it under [`IDENTITY_ATOL`] /
    /// [`IDENTITY_RTOL`], never with `==`).
    #[must_use]
    pub fn identity_residual(&self) -> f64 {
        self.effects_sum() - self.total_active
    }

    /// Whether the identity holds within the documented combined
    /// tolerance `IDENTITY_ATOL + IDENTITY_RTOL × |total_active|`
    /// (NS-20).
    #[must_use]
    pub fn identity_holds(&self) -> bool {
        let bound = IDENTITY_ATOL + IDENTITY_RTOL * self.total_active.abs();
        self.identity_residual().abs() <= bound
    }
}

/// Brinson-Fachler attribution over index-aligned sector weights and
/// returns.
///
/// See the module documentation for the formula variant, the arithmetic
/// identity, and the edge policies (sector alignment, zero benchmark
/// weight, NaN rejection).
///
/// # Errors
/// [`BrinsonError::LengthMismatch`] when the four input slices differ in
/// length; [`BrinsonError::NonFinite`] when any weight or return is NaN
/// or infinite (NS-23).
pub fn brinson(
    portfolio_weights: &[f64],
    benchmark_weights: &[f64],
    portfolio_returns: &[f64],
    benchmark_returns: &[f64],
) -> Result<Brinson, BrinsonError> {
    if !(portfolio_weights.len() == benchmark_weights.len()
        && benchmark_weights.len() == portfolio_returns.len()
        && portfolio_returns.len() == benchmark_returns.len())
    {
        return Err(BrinsonError::LengthMismatch);
    }
    // NS-23: non-finite inputs are rejected at the boundary.
    if portfolio_weights
        .iter()
        .chain(benchmark_weights)
        .chain(portfolio_returns)
        .chain(benchmark_returns)
        .any(|x| !x.is_finite())
    {
        return Err(BrinsonError::NonFinite);
    }
    let benchmark_total: f64 = benchmark_weights
        .iter()
        .zip(benchmark_returns)
        .map(|(&w, &r)| w * r)
        .sum();
    let portfolio_total: f64 = portfolio_weights
        .iter()
        .zip(portfolio_returns)
        .map(|(&w, &r)| w * r)
        .sum();
    let mut allocation = 0.0;
    let mut selection = 0.0;
    let mut interaction = 0.0;
    for i in 0..benchmark_weights.len() {
        allocation += (portfolio_weights[i] - benchmark_weights[i])
            * (benchmark_returns[i] - benchmark_total);
        // L-1: no division by the benchmark weight anywhere, so a zero
        // benchmark weight is safe (the selection term is simply zero).
        selection += benchmark_weights[i] * (portfolio_returns[i] - benchmark_returns[i]);
        interaction += (portfolio_weights[i] - benchmark_weights[i])
            * (portfolio_returns[i] - benchmark_returns[i]);
    }
    Ok(Brinson {
        allocation,
        selection,
        interaction,
        total_active: portfolio_total - benchmark_total,
        portfolio_return: portfolio_total,
        benchmark_return: benchmark_total,
    })
}

/// Brinson error variants.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BrinsonError {
    /// The four input slices are not all the same length.
    LengthMismatch,
    /// A weight or return was NaN or infinite (NS-23).
    NonFinite,
}

impl core::fmt::Display for BrinsonError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::LengthMismatch => write!(f, "input slices must be equal length"),
            Self::NonFinite => write!(f, "weights and returns must be finite"),
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for BrinsonError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn length_mismatch_is_an_error() {
        assert_eq!(
            brinson(&[1.0, 0.0], &[1.0], &[0.1, 0.2], &[0.1, 0.2]),
            Err(BrinsonError::LengthMismatch)
        );
    }

    #[test]
    fn non_finite_inputs_are_rejected_never_propagated() {
        // NS-23: NaN and infinities are boundary errors, not values.
        assert_eq!(
            brinson(&[f64::NAN], &[1.0], &[0.1], &[0.1]),
            Err(BrinsonError::NonFinite)
        );
        assert_eq!(
            brinson(&[1.0], &[f64::INFINITY], &[0.1], &[0.1]),
            Err(BrinsonError::NonFinite)
        );
        assert_eq!(
            brinson(&[1.0], &[1.0], &[f64::NEG_INFINITY], &[0.1]),
            Err(BrinsonError::NonFinite)
        );
    }

    #[test]
    fn empty_slices_yield_zero_effects() {
        let b = brinson(&[], &[], &[], &[]).expect("empty is valid");
        assert_eq!(
            b,
            Brinson {
                allocation: 0.0,
                selection: 0.0,
                interaction: 0.0,
                total_active: 0.0,
                portfolio_return: 0.0,
                benchmark_return: 0.0,
            }
        );
        assert!(b.identity_holds());
    }

    #[test]
    fn zero_benchmark_weight_is_finite_and_well_defined() {
        // L-1: no division by the benchmark weight anywhere.
        let b = brinson(&[0.3, 0.7], &[0.0, 1.0], &[0.05, 0.02], &[0.03, 0.01]).expect("finite");
        assert!(b.allocation.is_finite() && b.selection.is_finite() && b.interaction.is_finite());
        assert!(b.identity_holds());
        // The zero-weight sector contributes no selection.
        assert_eq!(b.selection, 0.02 - 0.01);
    }

    #[test]
    fn one_sided_sector_uses_zero_weight_on_the_other_side() {
        // Sector A only in the portfolio, sector B only in the
        // benchmark: the caller aligns to two indices with zero weights.
        let b = brinson(&[1.0, 0.0], &[0.0, 1.0], &[0.04, 0.0], &[0.0, 0.02]).expect("finite");
        assert!((b.allocation - (-0.02)).abs() <= 1e-12);
        assert!((b.selection - (-0.02)).abs() <= 1e-12);
        assert!((b.interaction - 0.06).abs() <= 1e-12);
        assert!(b.identity_holds());
    }

    #[test]
    fn identity_is_within_the_documented_tolerance() {
        let b = brinson(&[0.5, 0.5], &[0.4, 0.6], &[0.12, 0.01], &[0.10, 0.02]).expect("finite");
        let bound = IDENTITY_ATOL + IDENTITY_RTOL * b.total_active.abs();
        assert!(b.identity_residual().abs() <= bound, "{b:?}");
        assert!(b.identity_holds());
    }
}
