//! Stress testing (A-08): historical shock replay against a portfolio.
//!
//! A scenario is a set of per-asset return shocks over a historical
//! window (e.g. the 2022 rate-hike drawdown). The portfolio impact is
//! `Σ w_i × shock_i`, decomposed into per-asset contributions.

use alloc::vec::Vec;

/// Portfolio shock and per-asset contributions.
#[derive(Debug, Clone, PartialEq)]
pub struct StressResult {
    /// `Σ w_i × shock_i`.
    pub portfolio_shock: f64,
    /// Per-asset contributions, same order as the inputs.
    pub contributions: Vec<f64>,
}

/// Replay per-asset shocks against portfolio weights.
///
/// # Errors
/// Returns [`StressError::LengthMismatch`] when weights and shocks
/// differ in length.
pub fn replay(weights: &[f64], shocks: &[f64]) -> Result<StressResult, StressError> {
    if weights.len() != shocks.len() {
        return Err(StressError::LengthMismatch);
    }
    let contributions: Vec<f64> = weights.iter().zip(shocks).map(|(&w, &s)| w * s).collect();
    let portfolio_shock = contributions.iter().sum();
    Ok(StressResult {
        portfolio_shock,
        contributions,
    })
}

/// Stress error variants.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StressError {
    LengthMismatch,
}

impl core::fmt::Display for StressError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::LengthMismatch => write!(f, "weights and shocks must be equal length"),
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for StressError {}
