//! Efficient frontier (A-10): Markowitz mean-variance frontier and the
//! tangency portfolio with a risk-free asset.
//!
//! ## Math
//!
//! Given expected returns `μ` (n) and a covariance matrix `Σ` (n x n),
//! every linear solve below is `Σ x = b` computed by elimination
//! (`linalg::solve`, the estate num-linalg algorithm), **never** by
//! forming `Σ⁻¹` explicitly. With `x₁ = Σ⁻¹1` and `x₂ = Σ⁻¹μ`:
//!
//! - `A = 1′x₁`, `B = 1′x₂ = μ′x₁`, `C = μ′x₂`, `D = AC − B²`
//! - frontier weights for target return `m`:
//!   `w(m) = ((C − mB)/D)·x₁ + ((mA − B)/D)·x₂`
//! - variance along the frontier: `(C − 2mB + m²A)/D`
//! - minimum-variance return `m₀ = B/A`, variance `1/A`
//! - tangency (max Sharpe) direction: `z = Σ⁻¹(μ − rf·1)`, weights
//!   `w_tan = z / (1′z)` (fully invested; negative entries are shorts)
//! - maximum Sharpe ratio over all portfolios:
//!   `SR_max = sqrt((μ − rf·1)′ Σ⁻¹ (μ − rf·1))`
//!
//! The frontier is sampled on the efficient half: target returns from
//! `m₀` up to the largest expected return, so risk is non-decreasing
//! along the returned series.
//!
//! ## Numeric policy (NUMERIC-STANDARD)
//!
//! - Returns, risks, and weights are `f64` ratios (NS-7, NS-8): weights
//!   are portfolio fractions summing to one, not stored basis points.
//! - Comparisons of approximate quantities use the combined form
//!   `|a − b| <= FRONTIER_ATOL + FRONTIER_RTOL·|b|` (NS-20, NS-22).
//! - Non-finite inputs are rejected at the boundary (NS-23); NaN is
//!   never propagated into a result.
//! - A variance that rounds slightly negative is clamped to zero before
//!   the square root; the clamp is documented, not silent.
//!
//! ## Edge policies
//!
//! - **Empty** `μ`: [`FrontierError::Empty`] (a portfolio needs an asset).
//! - **Shape mismatch** (`Σ` not `n x n`): [`FrontierError::DimensionMismatch`].
//! - **Singular `Σ`** (L-1, zero-denominator resilience): `solve` returns
//!   `None` and it is surfaced as [`FrontierError::Singular`], never a
//!   panic and never garbage marked as a result.
//! - **NaN or infinity** in `μ`, `Σ`, or `rf`: [`FrontierError::NonFinite`].
//! - **`n_points` 0**: `Ok(vec![])`; **1**: exactly the minimum-variance
//!   point. `n_points` larger than 1 samples `[m₀, max μ]` evenly.
//! - **Degenerate**: `μ` constant (D = 0, the frontier collapses to one
//!   point) or a tangency direction summing to zero
//!   ([`FrontierError::Degenerate`]).

use crate::fm::sqrt;
use crate::linalg;
use alloc::vec;
use alloc::vec::Vec;

/// Absolute tolerance for frontier comparisons (NS-20).
///
/// Justified by input precision (NS-21): f64 carries about 1e-16
/// relative, each frontier quantity is a handful of summed products, so
/// 1e-12 discriminates a wrong formula (O(1) residual) from float noise
/// (NS-24).
pub const FRONTIER_ATOL: f64 = 1e-12;

/// Relative tolerance for frontier comparisons (NS-20), paired with
/// [`FRONTIER_ATOL`] for the combined form (NS-22).
pub const FRONTIER_RTOL: f64 = 1e-12;

/// `D = AC − B²` at or below this magnitude means the frontier is
/// degenerate: `μ` is (numerically) constant, so every target return
/// has the same weights.
const DEGENERATE_D: f64 = 1e-14;

/// A normalized direction whose components sum to at most this is not a
/// portfolio (L-1: the normalization would divide by zero).
const ZERO_SUM: f64 = 1e-14;

/// Frontier error variants.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrontierError {
    /// The mean vector is empty.
    Empty,
    /// `μ` and `Σ` disagree in dimension, or `Σ` is not square.
    DimensionMismatch,
    /// A mean, covariance entry, or the risk-free rate was NaN or
    /// infinite (NS-23).
    NonFinite,
    /// `Σ` is singular: the linear solve was refused (L-1).
    Singular,
    /// The frontier or tangency direction is degenerate (`μ` constant,
    /// or a zero-sum tangency direction).
    Degenerate,
}

impl core::fmt::Display for FrontierError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Empty => write!(f, "at least one asset is required"),
            Self::DimensionMismatch => write!(f, "mu and covariance dimensions disagree"),
            Self::NonFinite => write!(f, "inputs must be finite (NS-23)"),
            Self::Singular => write!(f, "covariance is singular"),
            Self::Degenerate => write!(f, "frontier or tangency direction is degenerate"),
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for FrontierError {}

/// One frontier point: the target return and the weights that reach it.
#[derive(Debug, Clone, PartialEq)]
pub struct FrontierPoint {
    /// Realized expected return `w′μ`.
    pub target: f64,
    /// Portfolio variance `w′Σw`.
    pub variance: f64,
    /// Portfolio weights (fractions summing to one).
    pub weights: Vec<f64>,
}

/// The tangency (maximum Sharpe) portfolio.
#[derive(Debug, Clone, PartialEq)]
pub struct Tangency {
    /// Portfolio weights (fractions summing to one).
    pub weights: Vec<f64>,
    /// Realized expected return `w′μ`.
    pub expected_return: f64,
    /// Portfolio variance `w′Σw`.
    pub variance: f64,
    /// Annualised Sharpe with the given daily `rf`.
    pub sharpe_annual: f64,
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Reject empty, mismatched, and non-finite `(μ, Σ)` inputs (NS-23).
fn validate(mu: &[f64], cov: &[Vec<f64>]) -> Result<(), FrontierError> {
    if mu.is_empty() {
        return Err(FrontierError::Empty);
    }
    if cov.len() != mu.len() || cov.iter().any(|row| row.len() != mu.len()) {
        return Err(FrontierError::DimensionMismatch);
    }
    if mu
        .iter()
        .chain(cov.iter().flatten())
        .any(|x| !x.is_finite())
    {
        return Err(FrontierError::NonFinite);
    }
    Ok(())
}

/// One right-hand side of `Σ x = b`, by elimination. No inverse is ever
/// formed; singularity is a typed error (L-1).
fn solve_cov(cov: &[Vec<f64>], b: &[f64]) -> Result<Vec<f64>, FrontierError> {
    let mut a = cov.to_vec();
    let mut rhs = b.to_vec();
    linalg::solve(&mut a, &mut rhs).ok_or(FrontierError::Singular)
}

/// The Merton invariants from two solves (`Σ⁻¹1`, `Σ⁻¹μ`).
struct Merton {
    x1: Vec<f64>,
    x2: Vec<f64>,
    a: f64,
    b: f64,
    c: f64,
}

impl Merton {
    fn new(mu: &[f64], cov: &[Vec<f64>]) -> Result<Self, FrontierError> {
        validate(mu, cov)?;
        let ones = vec![1.0; mu.len()];
        let x1 = solve_cov(cov, &ones)?;
        let x2 = solve_cov(cov, mu)?;
        let a = x1.iter().sum();
        let b = dot(mu, &x1);
        let c = dot(mu, &x2);
        Ok(Self { x1, x2, a, b, c })
    }

    fn d(&self) -> f64 {
        self.a * self.c - self.b * self.b
    }

    /// Frontier weights for a target return (Merton closed form).
    fn weights(&self, target: f64) -> Vec<f64> {
        let d = self.d();
        self.x1
            .iter()
            .zip(&self.x2)
            .map(|(&o, &x)| {
                ((self.c - target * self.b) / d) * o + ((target * self.a - self.b) / d) * x
            })
            .collect()
    }
}

/// Portfolio return `w′μ` and variance `w′Σw`.
#[must_use]
pub fn portfolio_stats(weights: &[f64], mu: &[f64], cov: &[Vec<f64>]) -> (f64, f64) {
    let ret: f64 = weights.iter().zip(mu).map(|(&w, &m)| w * m).sum();
    let w_cov = linalg::dot_mat(weights, cov);
    let var: f64 = weights.iter().zip(w_cov).map(|(&w, c)| w * c).sum();
    (ret, var)
}

/// Frontier weights for a target return (Merton closed form).
///
/// The `Option` form of the edge policy: `None` for empty or
/// mismatched inputs, non-finite values, a singular covariance, or a
/// degenerate frontier. See [`frontier_points`] for the typed form.
#[must_use]
pub fn frontier_weights(mu: &[f64], cov: &[Vec<f64>], target: f64) -> Option<Vec<f64>> {
    if !target.is_finite() {
        return None;
    }
    let merton = Merton::new(mu, cov).ok()?;
    if merton.d().abs() < DEGENERATE_D {
        return None;
    }
    Some(merton.weights(target))
}

/// The frontier sampled over explicit `targets`, with weights.
#[must_use]
pub fn frontier(mu: &[f64], cov: &[Vec<f64>], targets: &[f64]) -> Option<Vec<FrontierPoint>> {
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
        .collect::<Option<Vec<_>>>()
}

/// The mean-variance frontier as `(risk, return)` pairs: `risk` is the
/// standard deviation `sqrt(w′Σw)`, `return` is `w′μ`.
///
/// Samples `n_points` target returns evenly from the minimum-variance
/// return `m₀ = B/A` to the largest expected return, so risk is
/// non-decreasing along the series (the efficient half). `n_points = 0`
/// yields an empty vector; `n_points = 1` yields exactly the
/// minimum-variance point. If `max μ <= m₀` every point is the
/// minimum-variance point.
///
/// # Errors
/// [`FrontierError`] per the module edge policies: empty inputs, shape
/// mismatch, non-finite values (NS-23), singular covariance (L-1), or a
/// degenerate frontier.
pub fn frontier_points(
    mu: &[f64],
    cov: &[Vec<f64>],
    n_points: usize,
) -> Result<Vec<(f64, f64)>, FrontierError> {
    let merton = Merton::new(mu, cov)?;
    if n_points == 0 {
        return Ok(Vec::new());
    }
    // One asset: the only portfolio is the asset, and D = 0 by
    // construction (mu is trivially proportional to 1). The frontier is
    // that single point.
    if mu.len() == 1 {
        let var = cov[0][0];
        if var <= 0.0 {
            return Err(FrontierError::Degenerate);
        }
        return Ok(vec![(sqrt(var), mu[0]); n_points]);
    }
    let d = merton.d();
    if merton.a <= 0.0 || d.abs() < DEGENERATE_D {
        return Err(FrontierError::Degenerate);
    }
    let lo = merton.b / merton.a;
    let hi = mu.iter().copied().fold(f64::NEG_INFINITY, f64::max).max(lo);
    // Sampling form that avoids the `AC - B^2` cancellation: with
    // `q = mu - lo*1` and `y = Sigma^-1 q`,
    //   w(m) = x1/A + (m - lo) * y / (q'y)
    // is the same Merton closed form, but it never divides a difference
    // of two O(1) products by `D`. A nearly-constant `mu` makes `D` tiny
    // and the direct form loses most of its significant digits, while
    // here the minimum-variance point is exactly `x1/A`.
    let q: Vec<f64> = mu.iter().map(|m| m - lo).collect();
    let y: Vec<f64> = merton
        .x2
        .iter()
        .zip(&merton.x1)
        .map(|(x2, x1)| x2 - lo * x1)
        .collect();
    let denom = dot(&q, &y);
    if denom == 0.0 {
        return Err(FrontierError::Degenerate);
    }
    let mut points = Vec::with_capacity(n_points);
    for i in 0..n_points {
        let target = if n_points == 1 {
            lo
        } else {
            let t = i as f64 / (n_points - 1) as f64;
            lo + t * (hi - lo)
        };
        let w: Vec<f64> = merton
            .x1
            .iter()
            .zip(&y)
            .map(|(x1, y)| x1 / merton.a + (target - lo) * y / denom)
            .collect();
        let (ret, var) = portfolio_stats(&w, mu, cov);
        // rounding can push the minimum-variance point marginally
        // negative; the clamp is documented (module numeric policy).
        points.push((sqrt(var.max(0.0)), ret));
    }
    Ok(points)
}

/// Tangency (maximum Sharpe) weights: `w ∝ Σ⁻¹(μ − rf·1)`, normalized
/// to sum to one (fully invested; negative entries are shorts).
///
/// The direction is scale-free; when `1′z < 0` the normalized portfolio
/// points opposite to `z` and its realized Sharpe is negative. The
/// maximum Sharpe ratio itself is [`max_sharpe`], which is independent
/// of the normalization.
///
/// # Errors
/// [`FrontierError`] per the module edge policies, plus
/// [`FrontierError::Degenerate`] when the direction sums to zero
/// (L-1: no normalization exists).
pub fn tangency_weights(mu: &[f64], cov: &[Vec<f64>], rf: f64) -> Result<Vec<f64>, FrontierError> {
    validate(mu, cov)?;
    if !rf.is_finite() {
        return Err(FrontierError::NonFinite);
    }
    let excess: Vec<f64> = mu.iter().map(|m| m - rf).collect();
    let z = solve_cov(cov, &excess)?;
    let total: f64 = z.iter().sum();
    if total.abs() < ZERO_SUM {
        return Err(FrontierError::Degenerate);
    }
    Ok(z.iter().map(|x| x / total).collect())
}

/// Maximum Sharpe ratio over all portfolios:
/// `sqrt((μ − rf·1)′ Σ⁻¹ (μ − rf·1))`.
///
/// Zero when every expected return equals `rf`, or when the quadratic
/// form is not positive (a covariance outside the positive-definite
/// cone).
///
/// # Errors
/// [`FrontierError`] per the module edge policies (the same boundary
/// checks as [`tangency_weights`]).
pub fn max_sharpe(mu: &[f64], cov: &[Vec<f64>], rf: f64) -> Result<f64, FrontierError> {
    validate(mu, cov)?;
    if !rf.is_finite() {
        return Err(FrontierError::NonFinite);
    }
    let excess: Vec<f64> = mu.iter().map(|m| m - rf).collect();
    let z = solve_cov(cov, &excess)?;
    let q: f64 = dot(&excess, &z);
    if q > 0.0 {
        Ok(sqrt(q))
    } else {
        Ok(0.0)
    }
}

/// Tangency portfolio with its statistics.
///
/// The `Option` form of the edge policy; see [`tangency_weights`] for
/// the typed form. `sharpe_annual` is the per-period Sharpe scaled by
/// `sqrt(252)` (daily returns assumed).
#[must_use]
pub fn tangency_portfolio(mu: &[f64], cov: &[Vec<f64>], rf: f64) -> Option<Tangency> {
    let w = tangency_weights(mu, cov, rf).ok()?;
    let (ret, var) = portfolio_stats(&w, mu, cov);
    let sd = sqrt(var.max(0.0));
    let sharpe_annual = if sd > 0.0 {
        (ret - rf) / sd * sqrt(252.0)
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

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(not(feature = "std"))]
    use alloc::vec;

    fn sample() -> (Vec<f64>, Vec<Vec<f64>>) {
        (
            vec![0.10, 0.20, 0.15],
            vec![
                vec![0.040, 0.018, 0.012],
                vec![0.018, 0.090, 0.024],
                vec![0.012, 0.024, 0.050],
            ],
        )
    }

    #[test]
    fn empty_mean_is_an_error() {
        assert_eq!(frontier_points(&[], &[], 5), Err(FrontierError::Empty));
        assert_eq!(max_sharpe(&[], &[], 0.0), Err(FrontierError::Empty));
    }

    #[test]
    fn shape_mismatch_is_an_error() {
        let (mu, cov) = sample();
        assert_eq!(
            frontier_points(&mu[..2], &cov, 5),
            Err(FrontierError::DimensionMismatch)
        );
        let ragged = vec![vec![1.0, 0.0], vec![0.0]];
        assert_eq!(
            frontier_points(&[0.1, 0.2], &ragged, 5),
            Err(FrontierError::DimensionMismatch)
        );
        assert_eq!(
            tangency_weights(&mu, &cov[..2], 0.02),
            Err(FrontierError::DimensionMismatch)
        );
    }

    #[test]
    fn non_finite_inputs_are_rejected_never_propagated() {
        let (mut mu, cov) = sample();
        mu[1] = f64::NAN;
        assert_eq!(frontier_points(&mu, &cov, 5), Err(FrontierError::NonFinite));
        assert_eq!(max_sharpe(&mu, &cov, 0.0), Err(FrontierError::NonFinite));

        let (mu, mut cov2) = sample();
        cov2[0][1] = f64::INFINITY;
        assert_eq!(
            frontier_points(&mu, &cov2, 5),
            Err(FrontierError::NonFinite)
        );

        let (mu, cov3) = sample();
        assert_eq!(
            tangency_weights(&mu, &cov3, f64::NAN),
            Err(FrontierError::NonFinite)
        );
        assert_eq!(
            max_sharpe(&mu, &cov3, f64::INFINITY),
            Err(FrontierError::NonFinite)
        );
    }

    #[test]
    fn singular_covariance_is_a_typed_error() {
        // L-1: the solve refuses; no division by a zero pivot happens.
        let cov = vec![vec![1.0, 1.0], vec![1.0, 1.0]];
        assert_eq!(
            frontier_points(&[0.1, 0.2], &cov, 5),
            Err(FrontierError::Singular)
        );
        assert_eq!(
            tangency_weights(&[0.1, 0.2], &cov, 0.0),
            Err(FrontierError::Singular)
        );
        assert_eq!(
            max_sharpe(&[0.1, 0.2], &cov, 0.0),
            Err(FrontierError::Singular)
        );
        assert_eq!(frontier_weights(&[0.1, 0.2], &cov, 0.15), None);
    }

    #[test]
    fn n_points_zero_is_empty_and_one_is_min_variance() {
        let (mu, cov) = sample();
        assert_eq!(frontier_points(&mu, &cov, 0), Ok(Vec::new()));

        let one = frontier_points(&mu, &cov, 1).expect("one point");
        assert_eq!(one.len(), 1);
        let merton = Merton::new(&mu, &cov).expect("merton");
        let expected_var = 1.0 / merton.a;
        assert!((one[0].0 * one[0].0 - expected_var).abs() < 1e-15);
        assert!((one[0].1 - merton.b / merton.a).abs() < 1e-15);
    }

    #[test]
    fn single_asset_frontier_is_its_own_point() {
        // risk = sd, return = mu, for every n_points.
        let pts = frontier_points(&[0.01], &[vec![0.04]], 3).expect("single asset");
        assert_eq!(pts.len(), 3);
        for (risk, ret) in pts {
            assert!((risk - 0.2).abs() < 1e-15);
            assert!((ret - 0.01).abs() < 1e-15);
        }
    }

    #[test]
    fn two_asset_min_variance_matches_the_analytic_formula() {
        let mu = vec![0.10, 0.20];
        let cov = vec![vec![0.04, 0.02], vec![0.02, 0.09]];
        let w1 = (cov[1][1] - cov[0][1]) / (cov[0][0] + cov[1][1] - 2.0 * cov[0][1]);
        let w = vec![w1, 1.0 - w1];
        let (ret, var) = portfolio_stats(&w, &mu, &cov);
        let pts = frontier_points(&mu, &cov, 1).expect("min variance");
        assert!((pts[0].0 - sqrt(var)).abs() < 1e-15);
        assert!((pts[0].1 - ret).abs() < 1e-15);
    }

    #[test]
    fn two_asset_tangency_matches_the_analytic_formula() {
        let mu = vec![0.10, 0.20];
        let cov = vec![vec![0.04, 0.02], vec![0.02, 0.09]];
        let rf = 0.03;
        let det = cov[0][0] * cov[1][1] - cov[0][1] * cov[0][1];
        // z = Sigma^-1 (mu - rf), written out for 2x2.
        let e1 = mu[0] - rf;
        let e2 = mu[1] - rf;
        let z1 = (cov[1][1] * e1 - cov[0][1] * e2) / det;
        let z2 = (-cov[0][1] * e1 + cov[0][0] * e2) / det;
        let total = z1 + z2;
        let w = tangency_weights(&mu, &cov, rf).expect("tangency");
        assert!((w[0] - z1 / total).abs() < 1e-15);
        assert!((w[1] - z2 / total).abs() < 1e-15);
        let sr = max_sharpe(&mu, &cov, rf).expect("max sharpe");
        assert!((sr - sqrt(e1 * z1 + e2 * z2)).abs() < 1e-15);
    }

    #[test]
    fn constant_mean_is_degenerate() {
        let mu = vec![0.05; 3];
        let cov = vec![
            vec![0.04, 0.0, 0.0],
            vec![0.0, 0.09, 0.0],
            vec![0.0, 0.0, 0.01],
        ];
        assert_eq!(
            frontier_points(&mu, &cov, 5),
            Err(FrontierError::Degenerate)
        );
        assert_eq!(frontier_weights(&mu, &cov, 0.05), None);
        // no tangency direction when every asset equals rf
        assert_eq!(
            tangency_weights(&mu, &cov, 0.05),
            Err(FrontierError::Degenerate)
        );
        assert_eq!(max_sharpe(&mu, &cov, 0.05), Ok(0.0));
    }

    #[test]
    fn tangency_weights_sum_to_one() {
        let (mu, cov) = sample();
        let w = tangency_weights(&mu, &cov, 0.02).expect("tangency");
        let total: f64 = w.iter().sum();
        assert!((total - 1.0).abs() < 1e-15);
    }

    #[test]
    fn legacy_api_still_agrees_with_the_new_one() {
        let (mu, cov) = sample();
        let rf = 0.02;
        let old = tangency_portfolio(&mu, &cov, rf).expect("legacy tangency");
        let new = tangency_weights(&mu, &cov, rf).expect("tangency");
        for (a, b) in old.weights.iter().zip(&new) {
            assert!((a - b).abs() < 1e-15);
        }
        let pts = frontier(&mu, &cov, &[0.05, 0.15]).expect("legacy frontier");
        let sampled = frontier_points(&mu, &cov, 2).expect("new frontier");
        assert_eq!(pts.len(), sampled.len());
    }
}
