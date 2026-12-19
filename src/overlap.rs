//! Holdings overlap (A-11): how much do two funds hold in common?
//!
//! Two complementary measures over a portfolio's holdings
//! (ticker -> weight):
//!
//! - **Jaccard** on the ticker sets: `|A ∩ B| / |A ∪ B|` (set overlap:
//!   which names are shared, weights ignored).
//! - **Weighted overlap**: `Σ min(wa_i, wb_i)` over shared tickers (the
//!   actively-shared weight: a pair holding the same 30% of weights in
//!   common scores 0.30).
//!
//! [`overlap_matrix`] applies the weighted measure to every pair of
//! portfolios and [`jaccard_matrix`] the set measure: both are
//! symmetric with a unit diagonal and entries in `[0, 1]`.
//!
//! ## Documented semantics
//!
//! - [`jaccard`] of two **empty** sets is **1.0**: both portfolios hold
//!   the same nothing (the empty set is a subset of itself). One empty
//!   and one non-empty set is 0.0.
//! - [`weighted_overlap`] returns the raw sum of minima, with no
//!   internal rescaling. When both portfolios are normalized to
//!   fractions (each sums to one) that sum is the shared fraction in
//!   `[0, 1]` and equals 1.0 for identical holdings. Percent weights
//!   give a percent result. The matrix functions normalize each
//!   portfolio first, so their entries are fractions regardless of the
//!   input unit.
//! - The matrix **diagonal is exactly 1.0** by definition (a portfolio
//!   fully overlaps itself); off-diagonal entries are computed once and
//!   mirrored, so symmetry is exact.
//!
//! ## Numeric policy (NUMERIC-STANDARD)
//!
//! - Scores are `f64` ratios (NS-7, NS-8); comparisons use the combined
//!   form `|a − b| <= atol + rtol·|b|` (NS-20, NS-22) with
//!   [`OVERLAP_ATOL`] / [`OVERLAP_RTOL`].
//! - Non-finite weights are rejected at the boundary (NS-23), never
//!   propagated into a score.
//! - An off-diagonal weighted score that rounds 1 ulp above 1.0 is
//!   clamped back into `[0, 1]`; the clamp is documented, not silent.

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

/// Absolute tolerance for overlap comparisons (NS-20).
///
/// Justified by input precision (NS-21): f64 carries about 1e-16
/// relative and a score is a short sum of products, so 1e-12 separates
/// float noise from a wrong formula (NS-24).
pub const OVERLAP_ATOL: f64 = 1e-12;

/// Relative tolerance for overlap comparisons (NS-20), paired with
/// [`OVERLAP_ATOL`] for the combined form (NS-22).
pub const OVERLAP_RTOL: f64 = 1e-12;

/// One portfolio's holdings: ticker -> weight.
///
/// Weights are any consistent non-negative unit (fractions or percent);
/// the matrix functions normalize each portfolio before scoring.
pub type Holdings = BTreeMap<String, f64>;

/// Jaccard index of two ticker sets: `|A ∩ B| / |A ∪ B|`.
///
/// Two empty sets score **1.0** (they hold the same nothing); one empty
/// set against a non-empty one scores 0.0.
#[must_use]
pub fn jaccard<K: Ord>(a: &BTreeSet<K>, b: &BTreeSet<K>) -> f64 {
    if a.is_empty() && b.is_empty() {
        return 1.0;
    }
    let shared = a.intersection(b).count();
    let union = a.len() + b.len() - shared;
    shared as f64 / union as f64
}

/// Sum of `min(wa_i, wb_i)` over shared tickers.
///
/// No internal rescaling: with fractional weights (each portfolio sums
/// to one) this is the shared fraction in `[0, 1]`; with percent
/// weights it is the shared percentage. See the module docs.
#[must_use]
pub fn weighted_overlap(a: &Holdings, b: &Holdings) -> f64 {
    a.iter()
        .filter_map(|(t, &wa)| b.get(t).map(|&wb| wa.min(wb)))
        .sum()
}

/// Dense square matrix of overlap scores, row-major.
#[derive(Debug, Clone, PartialEq)]
pub struct Matrix {
    rows: Vec<Vec<f64>>,
}

impl Matrix {
    fn filled(n: usize) -> Self {
        Self {
            rows: vec![vec![0.0; n]; n],
        }
    }

    /// Number of portfolios (the matrix is `dim x dim`).
    #[must_use]
    pub fn dim(&self) -> usize {
        self.rows.len()
    }

    /// Score at `(i, j)`, or `None` outside the matrix.
    #[must_use]
    pub fn get(&self, i: usize, j: usize) -> Option<f64> {
        self.rows.get(i).and_then(|r| r.get(j)).copied()
    }

    /// Row `i`, or `None` outside the matrix.
    #[must_use]
    pub fn row(&self, i: usize) -> Option<&[f64]> {
        self.rows.get(i).map(Vec::as_slice)
    }

    /// The rows as a slice of slices.
    #[must_use]
    pub fn as_slice(&self) -> &[Vec<f64>] {
        &self.rows
    }

    /// Whether `m[i][j] == m[j][i]` for every pair within `tol`.
    #[must_use]
    pub fn is_symmetric(&self, tol: f64) -> bool {
        let n = self.dim();
        (0..n).all(|i| (0..n).all(|j| (self.rows[i][j] - self.rows[j][i]).abs() <= tol))
    }
}

/// Overlap error variants.
#[derive(Debug, Clone, PartialEq)]
pub enum OverlapError {
    /// The portfolio at this index has no holdings.
    EmptyPortfolio(usize),
    /// The ticker in this portfolio carries a negative weight.
    NegativeWeight { portfolio: usize, ticker: String },
    /// The ticker in this portfolio carries a NaN or infinite weight
    /// (NS-23).
    NonFiniteWeight { portfolio: usize, ticker: String },
    /// The portfolio's weights do not sum to a positive finite number,
    /// so it cannot be normalized.
    InvalidTotalWeight(usize),
}

impl core::fmt::Display for OverlapError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::EmptyPortfolio(i) => write!(f, "portfolio {i} has no holdings"),
            Self::NegativeWeight { portfolio, ticker } => {
                write!(f, "portfolio {portfolio}: negative weight for {ticker}")
            }
            Self::NonFiniteWeight { portfolio, ticker } => {
                write!(f, "portfolio {portfolio}: non-finite weight for {ticker}")
            }
            Self::InvalidTotalWeight(i) => {
                write!(
                    f,
                    "portfolio {i}: weights must sum to a positive finite total"
                )
            }
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for OverlapError {}

/// Validate every portfolio: non-empty, finite non-negative weights,
/// positive finite total.
fn validate(portfolios: &[Holdings]) -> Result<(), OverlapError> {
    for (i, p) in portfolios.iter().enumerate() {
        if p.is_empty() {
            return Err(OverlapError::EmptyPortfolio(i));
        }
        let mut total = 0.0;
        for (t, &w) in p {
            if !w.is_finite() {
                return Err(OverlapError::NonFiniteWeight {
                    portfolio: i,
                    ticker: t.clone(),
                });
            }
            if w < 0.0 {
                return Err(OverlapError::NegativeWeight {
                    portfolio: i,
                    ticker: t.clone(),
                });
            }
            total += w;
        }
        if !total.is_finite() || total <= 0.0 {
            return Err(OverlapError::InvalidTotalWeight(i));
        }
    }
    Ok(())
}

/// Validate, then rescale each portfolio to fractions summing to one.
fn normalized(portfolios: &[Holdings]) -> Result<Vec<Holdings>, OverlapError> {
    validate(portfolios)?;
    Ok(portfolios
        .iter()
        .map(|p| {
            let total: f64 = p.values().sum();
            p.iter().map(|(t, &w)| (t.clone(), w / total)).collect()
        })
        .collect())
}

/// Weighted holdings overlap matrix: `m[i][j] = Σ min(w_i, w_j)` on
/// normalized weights.
///
/// Symmetric with an exact unit diagonal; entries in `[0, 1]`.
///
/// # Errors
/// [`OverlapError::EmptyPortfolio`], [`OverlapError::NegativeWeight`],
/// [`OverlapError::NonFiniteWeight`], or
/// [`OverlapError::InvalidTotalWeight`] when a portfolio is not a valid
/// weight vector.
pub fn overlap_matrix(portfolios: &[Holdings]) -> Result<Matrix, OverlapError> {
    let norm = normalized(portfolios)?;
    let n = norm.len();
    let mut m = Matrix::filled(n);
    for i in 0..n {
        m.rows[i][i] = 1.0;
        for j in (i + 1)..n {
            // 1-ulp rounding can push the sum just past 1.0; the score is
            // a fraction, so clamp it back (documented in the module).
            let v = weighted_overlap(&norm[i], &norm[j]).clamp(0.0, 1.0);
            m.rows[i][j] = v;
            m.rows[j][i] = v;
        }
    }
    Ok(m)
}

/// Jaccard (ticker set) overlap matrix: `m[i][j] = |A ∩ B| / |A ∪ B|`.
///
/// Symmetric with an exact unit diagonal; entries in `[0, 1]`.
///
/// # Errors
/// Same validation as [`overlap_matrix`]: every portfolio must hold at
/// least one ticker with a valid weight vector.
pub fn jaccard_matrix(portfolios: &[Holdings]) -> Result<Matrix, OverlapError> {
    validate(portfolios)?;
    let sets: Vec<BTreeSet<&str>> = portfolios
        .iter()
        .map(|p| p.keys().map(String::as_str).collect())
        .collect();
    let n = sets.len();
    let mut m = Matrix::filled(n);
    for i in 0..n {
        m.rows[i][i] = 1.0;
        for j in (i + 1)..n {
            let v = jaccard(&sets[i], &sets[j]);
            m.rows[i][j] = v;
            m.rows[j][i] = v;
        }
    }
    Ok(m)
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::collections::BTreeSet;
    #[cfg(not(feature = "std"))]
    use alloc::vec;

    fn holdings(pairs: &[(&str, f64)]) -> Holdings {
        pairs.iter().map(|(t, w)| ((*t).into(), *w)).collect()
    }

    fn set(items: &[&str]) -> BTreeSet<String> {
        items.iter().map(|s| (*s).into()).collect()
    }

    #[test]
    fn jaccard_empty_semantics_are_documented() {
        let empty = BTreeSet::<String>::new();
        // empty-empty: both hold the same nothing.
        assert_eq!(jaccard(&empty, &empty), 1.0);
        // empty-other: nothing in common.
        assert_eq!(jaccard(&empty, &set(&["AAPL"])), 0.0);
        assert_eq!(jaccard(&set(&["AAPL"]), &empty), 0.0);
    }

    #[test]
    fn jaccard_is_the_shared_fraction_of_the_union() {
        let a = set(&["AAPL", "MSFT", "NVDA"]);
        let b = set(&["NVDA", "AAPL", "TSLA"]);
        // shared 2, union 4.
        assert_eq!(jaccard(&a, &b), 0.5);
        assert_eq!(jaccard(&a, &a), 1.0);
        assert_eq!(jaccard(&a, &set(&["GLD"])), 0.0);
    }

    #[test]
    fn weighted_overlap_sums_the_minima_and_is_exactly_symmetric() {
        let a = holdings(&[("AAPL", 0.6), ("MSFT", 0.3), ("NVDA", 0.1)]);
        let b = holdings(&[("AAPL", 0.2), ("NVDA", 0.5), ("TSLA", 0.3)]);
        // min: AAPL 0.2 + NVDA 0.1.
        assert!((weighted_overlap(&a, &b) - 0.3).abs() < OVERLAP_ATOL);
        // Same terms in the same sorted-key order: bit-identical.
        assert_eq!(
            weighted_overlap(&a, &b).to_bits(),
            weighted_overlap(&b, &a).to_bits()
        );
        assert!((weighted_overlap(&a, &a) - 1.0).abs() < OVERLAP_ATOL);
    }

    #[test]
    fn matrix_is_symmetric_with_unit_diagonal_and_bounded() {
        let portfolios = [
            holdings(&[("AAPL", 50.0), ("MSFT", 30.0), ("NVDA", 20.0)]),
            holdings(&[("AAPL", 20.0), ("NVDA", 50.0), ("TSLA", 30.0)]),
            holdings(&[("GLD", 100.0)]),
        ];
        for m in [
            overlap_matrix(&portfolios).expect("valid"),
            jaccard_matrix(&portfolios).expect("valid"),
        ] {
            assert_eq!(m.dim(), 3);
            assert!(m.is_symmetric(0.0));
            for i in 0..m.dim() {
                assert_eq!(m.get(i, i), Some(1.0));
                for j in 0..m.dim() {
                    let v = m.get(i, j).expect("in range");
                    assert!((0.0..=1.0).contains(&v), "{v}");
                }
            }
        }
    }

    #[test]
    fn weighted_matrix_normalizes_the_input_unit() {
        // Same portfolio in percent and in fractions: identical matrix.
        let pct = holdings(&[("AAPL", 60.0), ("MSFT", 40.0)]);
        let frac = holdings(&[("AAPL", 0.6), ("MSFT", 0.4)]);
        let m = overlap_matrix(&[pct, frac]).expect("valid");
        assert!((m.get(0, 1).expect("pair") - 1.0).abs() < OVERLAP_ATOL);
        assert_eq!(m.get(0, 1), m.get(1, 0));
    }

    #[test]
    fn empty_slice_is_the_empty_matrix() {
        let m = overlap_matrix(&[]).expect("vacuous");
        assert_eq!(m.dim(), 0);
        assert_eq!(jaccard_matrix(&[]).expect("vacuous").dim(), 0);
    }

    #[test]
    fn invalid_portfolios_are_rejected() {
        assert_eq!(
            overlap_matrix(&[Holdings::new()]),
            Err(OverlapError::EmptyPortfolio(0))
        );
        assert_eq!(
            overlap_matrix(&[holdings(&[("AAPL", -1.0)])]),
            Err(OverlapError::NegativeWeight {
                portfolio: 0,
                ticker: "AAPL".into()
            })
        );
        assert_eq!(
            overlap_matrix(&[holdings(&[("AAPL", f64::NAN)])]),
            Err(OverlapError::NonFiniteWeight {
                portfolio: 0,
                ticker: "AAPL".into()
            })
        );
        assert_eq!(
            overlap_matrix(&[holdings(&[("AAPL", 0.0)])]),
            Err(OverlapError::InvalidTotalWeight(0))
        );
        // A total that overflows to infinity cannot be normalized either.
        assert_eq!(
            overlap_matrix(&[holdings(&[("A", f64::MAX), ("B", f64::MAX)])]),
            Err(OverlapError::InvalidTotalWeight(0))
        );
    }

    #[test]
    fn jaccard_distance_obeys_the_triangle_inequality() {
        let a = set(&["A", "B"]);
        let b = set(&["B", "C"]);
        let c = set(&["C", "D"]);
        let d = |x: &BTreeSet<String>, y: &BTreeSet<String>| 1.0 - jaccard(x, y);
        assert!(d(&a, &b) + d(&b, &c) >= d(&a, &c) - 1e-12);
    }
}
