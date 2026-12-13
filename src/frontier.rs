//! Efficient frontier (A-10): Markowitz mean-variance closed form and
//! the tangency portfolio, computed from a mean vector and covariance
//! matrix via the Merton identities.
//!
//! The unconstrained frontier for target return `m`:
//! `w(m) = Σ⁻¹ [ ((C − mB)/D)·1 + ((mA − B)/D)·μ ]`
//! with `A = 1′Σ⁻¹1`, `B = 1′Σ⁻¹μ`, `C = μ′Σ⁻¹μ`, `D = AC − B²`.
//! Variance along the frontier: `(C − 2mB + m²A)/D`.
//!
//! Golden fixture: numpy's own solver on a real SPY/QQQ/AGG window
//! (tolerance 1e-12 — the closed form and numpy agree to float
//! precision). The fixture's negative tangency Sharpe is correct: AGG
//! sits below the risk-free rate in that window.

use crate::linalg;
use alloc::vec;
use alloc::vec::Vec;

#[derive(Debug, Clone, PartialEq)]
pub struct FrontierPoint {
    pub target: f64,
    pub variance: f64,
    pub weights: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Tangency {
    pub weights: Vec<f64>,
    pub expected_return: f64,
    pub variance: f64,
    /// Annualised Sharpe with the given daily rf.
    pub sharpe_annual: f64,
}

/// Portfolio return `w'μ` and variance `w'Σw`.
#[must_use]
pub fn portfolio_stats(weights: &[f64], mu: &[f64], cov: &[Vec<f64>]) -> (f64, f64) {
    let ret: f64 = weights.iter().zip(mu).map(|(&w, &m)| w * m).sum();
    let w_cov = linalg::dot_mat(weights, cov);
    let var: f64 = weights.iter().zip(w_cov).map(|(&w, c)| w * c).sum();
    (ret, var)
}

/// Frontier weights for a target return (Merton closed form).
#[must_use]
pub fn frontier_weights(mu: &[f64], cov: &[Vec<f64>], target: f64) -> Option<Vec<f64>> {
    let inv = linalg::invert(cov)?;
    let n = mu.len() as f64;
    let ones = vec![1.0; mu.len()];
    let inv_ones = linalg::dot_mat(&ones, &inv);
    let inv_mu = linalg::dot_mat(mu, &inv);
    let a: f64 = ones.iter().zip(&inv_ones).map(|(&o, &x)| o * x).sum();
    let b: f64 = ones.iter().zip(&inv_mu).map(|(&o, &x)| o * x).sum();
    let c: f64 = mu.iter().zip(&inv_mu).map(|(&m, &x)| m * x).sum();
    let d = a * c - b * b;
    if d.abs() < 1e-14 {
        return None;
    }
    Some(
        inv_ones
            .iter()
            .zip(&inv_mu)
            .map(|(&o, &x)| ((c - target * b) / d) * o + ((target * a - b) / d) * x)
            .collect(),
    )
}

/// The frontier sampled over `targets`.
#[must_use]
pub fn frontier(mu: &[f64], cov: &[Vec<f64>], targets: &[f64]) -> Option<Vec<FrontierPoint>> {
    Some(
        targets
            .iter()
            .map(|&t| {
                let w = frontier_weights(mu, cov, t)?;
                let (ret, var) = portfolio_stats(&w, mu, cov);
                Some(FrontierPoint {
                    target: ret,
                    variance: var,
                    weights: w,
                })
            })
            .collect::<Option<Vec<_>>>()?,
    )
}

/// Tangency portfolio (max Sharpe): `Σ⁻¹(μ − rf)`, normalised to sum
/// to one.
#[must_use]
pub fn tangency_portfolio(mu: &[f64], cov: &[Vec<f64>], rf: f64) -> Option<Tangency> {
    let excess: Vec<f64> = mu.iter().map(|&m| m - rf).collect();
    let w = linalg::dot_mat(&excess, &linalg::invert(cov)?);
    let total: f64 = w.iter().sum();
    if total.abs() < 1e-14 {
        return None;
    }
    let w: Vec<f64> = w.iter().map(|&x| x / total).collect();
    let (ret, var) = portfolio_stats(&w, mu, cov);
    let sd = crate::fm::sqrt(var);
    let sharpe_annual = if sd > 0.0 {
        (ret - rf) / sd * crate::fm::sqrt(252.0)
    } else {
        0.0
    };
    Some(Tangency {
        weights: w,
        expected_return: ret,
        variance: var,
        sharpe_annual,
    })
}
