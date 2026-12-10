//! Brinson performance attribution (A-09): decompose active return
//! into allocation, selection, and interaction effects.
//!
//! - **Allocation**: `Σ (wp_i − wb_i) × (Rb_i − Rb_total)`
//! - **Selection**: `Σ wb_i × (Rp_i − Rb_i)`
//! - **Interaction**: `Σ (wp_i − wb_i) × (Rp_i − Rb_i)`
//! - The three effects sum to `Rp_total − Rb_total` (verified in the
//!   fixture).

use alloc::vec::Vec;

#[derive(Debug, Clone, PartialEq)]
pub struct Brinson {
    pub allocation: f64,
    pub selection: f64,
    pub interaction: f64,
    pub total_active: f64,
    pub portfolio_return: f64,
    pub benchmark_return: f64,
}

/// Brinson attribution over segment weights and returns.
///
/// # Errors
/// Returns [`BrinsonError::LengthMismatch`] when the four input
/// slices differ in length.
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
    LengthMismatch,
}

impl core::fmt::Display for BrinsonError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::LengthMismatch => write!(f, "input slices must be equal length"),
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for BrinsonError {}
