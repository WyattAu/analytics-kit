//! Style box (A-07): 3x3 placement from Fama-French factor loadings.
//!
//! Two complementary placements share one axis convention:
//!
//! - [`style_cells`]: **relative** placement of a whole fund set by
//!   terciles of its SMB/HML loadings (the original A-07 surface,
//!   pinned by `style-box.json`).
//! - [`stylebox_from_loadings`] and [`classify`]: **absolute** placement
//!   of one portfolio against the documented [`DEFAULT_THRESHOLD`].
//!
//! Axis convention: the *size* loading is the SMB beta (positive tilts
//! small) and the *value* loading is the HML beta (positive tilts
//! value); *market* is the Mkt-RF beta. Bucket indices are
//! `0 = small | value`, `1 = mid | blend`, `2 = large | growth`.
//!
//! Numeric policy (NUMERIC-STANDARD): non-finite loadings are rejected
//! at the boundary (NS-23) and never compared. The classifier has no
//! ratio site, so the zero-denominator question (L-1) is structural: a
//! zero loading vector is a well-defined centre cell, and an empty
//! vector is rejected instead of guessed at. [`StyleScore`] is ordered
//! with [`f64::total_cmp`] (IEEE 754 totalOrder), which is total and
//! deterministic over every bit pattern.

use alloc::vec::Vec;
use core::cmp::Ordering;

/// Default placement threshold on a standardized loading.
///
/// A Fama-French loading is in units of the factor return standard
/// deviation, so `0.25` is a quarter of a factor standard deviation:
/// below it the tilt is not distinguishable from noise (centre bucket),
/// at or above it the tilt takes the outer bucket. Boundaries are
/// inclusive outward: exactly `+threshold` is the high bucket (small /
/// value), exactly `-threshold` is the low bucket (large / growth).
pub const DEFAULT_THRESHOLD: f64 = 0.25;

/// Number of values [`stylebox_from_loadings`] expects:
/// `[market, size, value]`.
pub const LOADING_ARITY: usize = 3;

/// Size axis of the style box.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Size {
    /// High SMB loading: small-cap tilt.
    Small,
    /// SMB loading inside the threshold band.
    Mid,
    /// Low SMB loading: large-cap tilt.
    Large,
}

impl Size {
    /// Display bucket, matching [`cell_name`]: `0 = small`, `2 = large`.
    #[must_use]
    pub const fn bucket(self) -> usize {
        match self {
            Self::Small => 0,
            Self::Mid => 1,
            Self::Large => 2,
        }
    }

    /// Lower-case display label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Small => "small",
            Self::Mid => "mid",
            Self::Large => "large",
        }
    }
}

/// Value-growth axis of the style box.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Style {
    /// High HML loading: value tilt.
    Value,
    /// HML loading inside the threshold band.
    Blend,
    /// Low HML loading: growth tilt.
    Growth,
}

impl Style {
    /// Display bucket, matching [`cell_name`]: `0 = value`, `2 = growth`.
    #[must_use]
    pub const fn bucket(self) -> usize {
        match self {
            Self::Value => 0,
            Self::Blend => 1,
            Self::Growth => 2,
        }
    }

    /// Lower-case display label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Value => "value",
            Self::Blend => "blend",
            Self::Growth => "growth",
        }
    }
}

/// One cell of the 3x3 style box.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct StyleBox {
    /// Size axis.
    pub size: Size,
    /// Value-growth axis.
    pub style: Style,
}

impl StyleBox {
    /// Build a cell.
    #[must_use]
    pub const fn new(size: Size, style: Style) -> Self {
        Self { size, style }
    }

    /// Row-major cell indices `(size, value)` matching [`cell_name`].
    #[must_use]
    pub const fn cell(self) -> (usize, usize) {
        (self.size.bucket(), self.style.bucket())
    }

    /// Display name, e.g. `"value-small"` (see [`cell_name`]).
    #[must_use]
    pub fn name(self) -> &'static str {
        cell_name(self.size.bucket(), self.style.bucket())
    }
}

/// One portfolio's factor loadings from an A-03 regression.
///
/// Fields are private: the constructor is the NS-23 boundary that rejects
/// non-finite values, so a `Loadings` in hand is always finite.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Loadings {
    market: f64,
    size: f64,
    value: f64,
}

impl Loadings {
    /// Validate and build from `(market, size, value)` loadings.
    ///
    /// # Errors
    /// [`StyleBoxError::NonFinite`] if any loading is NaN or infinite
    /// (NS-23: rejected at the boundary, never compared).
    pub fn new(market: f64, size: f64, value: f64) -> Result<Self, StyleBoxError> {
        if !market.is_finite() || !size.is_finite() || !value.is_finite() {
            return Err(StyleBoxError::NonFinite);
        }
        Ok(Self {
            market,
            size,
            value,
        })
    }

    /// From A-03 betas `[alpha, beta_mkt, beta_smb, beta_hml]`.
    ///
    /// # Errors
    /// [`StyleBoxError::NonFinite`] if a factor beta is not finite.
    pub fn from_ols(beta: &[f64; 4]) -> Result<Self, StyleBoxError> {
        Self::new(beta[1], beta[2], beta[3])
    }

    /// From a `[market, size, value]` slice.
    ///
    /// # Errors
    /// [`StyleBoxError::EmptyLoadings`] for an empty slice,
    /// [`StyleBoxError::WrongArity`] unless it has exactly
    /// [`LOADING_ARITY`] values, [`StyleBoxError::NonFinite`] as
    /// [`Loadings::new`].
    pub fn from_slice(loadings: &[f64]) -> Result<Self, StyleBoxError> {
        match loadings {
            [] => Err(StyleBoxError::EmptyLoadings),
            [market, size, value] => Self::new(*market, *size, *value),
            other => Err(StyleBoxError::WrongArity { got: other.len() }),
        }
    }

    /// Market (Mkt-RF) loading.
    #[must_use]
    pub const fn market(self) -> f64 {
        self.market
    }

    /// Size (SMB) loading: positive tilts small.
    #[must_use]
    pub const fn size(self) -> f64 {
        self.size
    }

    /// Value (HML) loading: positive tilts value.
    #[must_use]
    pub const fn value(self) -> f64 {
        self.value
    }
}

/// Style-box classification errors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StyleBoxError {
    /// An empty loading vector: no portfolio to classify.
    EmptyLoadings,
    /// Expected exactly [`LOADING_ARITY`] loadings.
    WrongArity {
        /// Number of values supplied.
        got: usize,
    },
    /// A NaN or infinite loading (NS-23), or a non-finite threshold.
    NonFinite,
    /// A threshold that is NaN, infinite, or negative.
    InvalidThreshold,
}

impl core::fmt::Display for StyleBoxError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::EmptyLoadings => write!(f, "empty loadings: no portfolio to classify"),
            Self::WrongArity { got } => write!(
                f,
                "expected {LOADING_ARITY} loadings (market, size, value), got {got}"
            ),
            Self::NonFinite => write!(f, "loadings must be finite"),
            Self::InvalidThreshold => write!(f, "threshold must be finite and non-negative"),
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for StyleBoxError {}

/// Placement score: the size and value loadings in a deterministic total
/// order.
///
/// The order is lexicographic on `(size, value)` with
/// [`f64::total_cmp`], i.e. IEEE 754 totalOrder on the bit patterns:
/// `-0.0 < +0.0`, NaN sorts below `-inf` or above `+inf` by sign, and
/// two scores compare `Equal` exactly when both axes are bit-identical.
/// It is total for every bit pattern, so it can never poison a sort the
/// way a `partial_cmp` can.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StyleScore {
    /// Size axis score: the SMB loading (positive tilts small).
    pub size: f64,
    /// Value axis score: the HML loading (positive tilts value).
    pub value: f64,
}

impl Eq for StyleScore {}

impl Ord for StyleScore {
    fn cmp(&self, other: &Self) -> Ordering {
        self.size
            .total_cmp(&other.size)
            .then_with(|| self.value.total_cmp(&other.value))
    }
}

impl PartialOrd for StyleScore {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// The placement score of validated loadings.
///
/// No ratio is taken, so there is no denominator to be zero (L-1): a zero
/// loading scores exactly `0.0`.
#[must_use]
pub fn style_score(loadings: &Loadings) -> StyleScore {
    StyleScore {
        size: loadings.size,
        value: loadings.value,
    }
}

/// Classify one portfolio against [`DEFAULT_THRESHOLD`].
///
/// Infallible: [`Loadings`] is finite by construction. The market loading
/// does not move the box - it scales the whole equity exposure, not the
/// style - but it is validated and carried so one value holds the whole
/// A-03 output.
#[must_use]
pub fn classify(loadings: &Loadings) -> StyleBox {
    let size = if loadings.size >= DEFAULT_THRESHOLD {
        Size::Small
    } else if loadings.size <= -DEFAULT_THRESHOLD {
        Size::Large
    } else {
        Size::Mid
    };
    let style = if loadings.value >= DEFAULT_THRESHOLD {
        Style::Value
    } else if loadings.value <= -DEFAULT_THRESHOLD {
        Style::Growth
    } else {
        Style::Blend
    };
    StyleBox::new(size, style)
}

/// Classify one portfolio against an explicit threshold.
///
/// Same rules as [`classify`] with `threshold` in place of
/// [`DEFAULT_THRESHOLD`]. With a zero threshold the centre bucket is
/// empty: a zero loading satisfies the first branch and takes the high
/// bucket.
///
/// # Errors
/// [`StyleBoxError::InvalidThreshold`] if `threshold` is NaN, infinite,
/// or negative.
pub fn classify_with_threshold(
    loadings: &Loadings,
    threshold: f64,
) -> Result<StyleBox, StyleBoxError> {
    if !threshold.is_finite() || threshold < 0.0 {
        return Err(StyleBoxError::InvalidThreshold);
    }
    let size = if loadings.size >= threshold {
        Size::Small
    } else if loadings.size <= -threshold {
        Size::Large
    } else {
        Size::Mid
    };
    let style = if loadings.value >= threshold {
        Style::Value
    } else if loadings.value <= -threshold {
        Style::Growth
    } else {
        Style::Blend
    };
    Ok(StyleBox::new(size, style))
}

/// Classify one portfolio from a `[market, size, value]` loading slice.
///
/// # Errors
/// [`StyleBoxError::EmptyLoadings`] for an empty slice (an absent
/// portfolio is not a style, so the centre cell is not invented),
/// [`StyleBoxError::WrongArity`] unless it has exactly [`LOADING_ARITY`]
/// values, [`StyleBoxError::NonFinite`] if any value is NaN or infinite
/// (NS-23).
pub fn stylebox_from_loadings(loadings: &[f64]) -> Result<StyleBox, StyleBoxError> {
    Ok(classify(&Loadings::from_slice(loadings)?))
}

/// Compute the style cell `(size_bucket, value_bucket)` for each loading
/// pair of a fund set. `smb_beta > 0` = small tilt; `hml_beta > 0` =
/// value tilt.
///
/// Relative placement by terciles: the breakpoints are the order
/// statistics `sorted[n/3]` and `sorted[2n/3]` (`lo`, `hi`), and an entry
/// is `0` if `<= lo`, `2` if `>= hi`, else `1`. Ties take the outer
/// bucket, and the low branch is tested first: when `lo == hi` (a single
/// entry or all values equal) every entry lands in bucket 0. The
/// classification is permutation-equivariant: permuting the set
/// permutes the cells and changes no cell.
///
/// An empty set has no cells (`Ok(vec![])`).
///
/// # Errors
/// [`StyleBoxError::NonFinite`] if any loading is NaN or infinite
/// (NS-23: rejected, never sorted into a bucket).
pub fn style_cells(loadings: &[(f64, f64)]) -> Result<Vec<(usize, usize)>, StyleBoxError> {
    if loadings
        .iter()
        .any(|&(s, h)| !s.is_finite() || !h.is_finite())
    {
        return Err(StyleBoxError::NonFinite);
    }
    if loadings.is_empty() {
        return Ok(Vec::new());
    }
    let mut smbs: Vec<f64> = loadings.iter().map(|l| l.0).collect();
    let mut hmls: Vec<f64> = loadings.iter().map(|l| l.1).collect();
    smbs.sort_by(|a, b| a.total_cmp(b));
    hmls.sort_by(|a, b| a.total_cmp(b));
    let n = loadings.len();
    let (smb_lo, smb_hi) = (smbs[n / 3], smbs[(2 * n) / 3]);
    let (hml_lo, hml_hi) = (hmls[n / 3], hmls[(2 * n) / 3]);
    Ok(loadings
        .iter()
        .map(|&(s, h)| {
            let size = if s <= smb_lo {
                0
            } else if s >= smb_hi {
                2
            } else {
                1
            };
            let value = if h <= hml_lo {
                0
            } else if h >= hml_hi {
                2
            } else {
                1
            };
            (size, value)
        })
        .collect())
}

/// Cell names for display: row-major `[size][value]`.
///
/// Indices are clamped to the 3x3 grid; `(0, 0)` is `"value-small"` and
/// `(2, 2)` is `"growth-large"`.
#[must_use]
pub fn cell_name(size: usize, value: usize) -> &'static str {
    const NAMES: [[&str; 3]; 3] = [
        ["value-small", "blend-small", "growth-small"],
        ["value-mid", "blend-mid", "growth-mid"],
        ["value-large", "blend-large", "growth-large"],
    ];
    NAMES[size.min(2)][value.min(2)]
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(not(feature = "std"))]
    use alloc::vec;

    fn loadings(market: f64, size: f64, value: f64) -> Loadings {
        Loadings::new(market, size, value).expect("finite")
    }

    #[test]
    fn empty_and_short_slices_are_rejected() {
        assert_eq!(
            stylebox_from_loadings(&[]),
            Err(StyleBoxError::EmptyLoadings)
        );
        assert_eq!(
            stylebox_from_loadings(&[1.0]),
            Err(StyleBoxError::WrongArity { got: 1 })
        );
        assert_eq!(
            stylebox_from_loadings(&[1.0, 0.0]),
            Err(StyleBoxError::WrongArity { got: 2 })
        );
        assert_eq!(
            stylebox_from_loadings(&[1.0; 4]),
            Err(StyleBoxError::WrongArity { got: 4 })
        );
    }

    #[test]
    fn non_finite_loadings_are_rejected() {
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(
                stylebox_from_loadings(&[1.0, bad, 0.0]),
                Err(StyleBoxError::NonFinite)
            );
            assert_eq!(
                stylebox_from_loadings(&[1.0, 0.0, bad]),
                Err(StyleBoxError::NonFinite)
            );
            assert_eq!(Loadings::new(bad, 0.0, 0.0), Err(StyleBoxError::NonFinite));
            assert_eq!(style_cells(&[(bad, 0.0)]), Err(StyleBoxError::NonFinite));
        }
    }

    #[test]
    fn all_nine_cells_are_reachable() {
        let sizes = [0.8, 0.0, -0.8];
        let values = [0.8, 0.0, -0.8];
        let expected_size = [Size::Small, Size::Mid, Size::Large];
        let expected_style = [Style::Value, Style::Blend, Style::Growth];
        for (i, &s) in sizes.iter().enumerate() {
            for (j, &v) in values.iter().enumerate() {
                let cell = classify(&loadings(1.0, s, v));
                assert_eq!(cell.size, expected_size[i]);
                assert_eq!(cell.style, expected_style[j]);
                assert_eq!(cell.cell(), (i, j));
            }
        }
    }

    #[test]
    fn threshold_boundaries_are_inclusive_outward() {
        let at = |s: f64, v: f64| classify(&loadings(1.0, s, v));
        assert_eq!(
            at(DEFAULT_THRESHOLD, DEFAULT_THRESHOLD),
            StyleBox::new(Size::Small, Style::Value)
        );
        assert_eq!(
            at(-DEFAULT_THRESHOLD, -DEFAULT_THRESHOLD),
            StyleBox::new(Size::Large, Style::Growth)
        );
        assert_eq!(
            at(DEFAULT_THRESHOLD - 1e-12, -DEFAULT_THRESHOLD + 1e-12),
            StyleBox::new(Size::Mid, Style::Blend)
        );
    }

    #[test]
    fn zero_loadings_are_the_centre_cell() {
        let box_ = classify(&loadings(0.0, 0.0, 0.0));
        assert_eq!(box_, StyleBox::new(Size::Mid, Style::Blend));
        assert_eq!(box_.name(), "blend-mid");
        assert_eq!(style_score(&loadings(0.0, -0.0, 0.0)).size, -0.0);
    }

    #[test]
    fn zero_threshold_empties_the_centre() {
        let l = loadings(1.0, 0.0, -0.0);
        assert_eq!(
            classify_with_threshold(&l, 0.0),
            Ok(StyleBox::new(Size::Small, Style::Value))
        );
    }

    #[test]
    fn invalid_threshold_is_rejected() {
        let l = loadings(1.0, 0.0, 0.0);
        for bad in [f64::NAN, f64::INFINITY, -1.0] {
            assert_eq!(
                classify_with_threshold(&l, bad),
                Err(StyleBoxError::InvalidThreshold)
            );
        }
    }

    #[test]
    fn empty_set_has_no_cells() {
        assert_eq!(style_cells(&[]), Ok(Vec::new()));
    }

    #[test]
    fn tercile_ties_take_the_low_bucket() {
        // n == 3 with all-equal loadings: lo == hi, the low branch wins.
        assert_eq!(
            style_cells(&[(0.2, -0.1); 3]),
            Ok(vec![(0, 0), (0, 0), (0, 0)])
        );
        // n == 1: both breakpoints are the single value.
        assert_eq!(style_cells(&[(0.5, 0.5)]), Ok(vec![(0, 0)]));
        // n == 2: the min takes bucket 0, the max bucket 2.
        assert_eq!(
            style_cells(&[(0.1, 0.1), (0.9, 0.9)]),
            Ok(vec![(0, 0), (2, 2)])
        );
    }

    #[test]
    fn score_is_totally_ordered() {
        let a = StyleScore {
            size: -0.0,
            value: 1.0,
        };
        let b = StyleScore {
            size: 0.0,
            value: 1.0,
        };
        let c = StyleScore {
            size: f64::NAN,
            value: 0.0,
        };
        assert!(a < b, "-0.0 sorts below +0.0 (totalOrder)");
        assert_eq!(a.cmp(&a), Ordering::Equal);
        assert_eq!(c.cmp(&c), Ordering::Equal, "NaN is ordered, not unordered");
        assert!(c > b || c < a);
        // transitivity over a small set: sort is deterministic and strict
        // (the vec is compared by total order, not by PartialEq: NaN is
        // never equal to itself under `==`)
        let mut v = [b, a, c];
        v.sort();
        assert!(v[0] < v[1] && v[1] < v[2]);
        assert_eq!(v[0].cmp(&a), Ordering::Equal);
        assert_eq!(v[1].cmp(&b), Ordering::Equal);
        assert_eq!(v[2].cmp(&c), Ordering::Equal);
    }

    #[test]
    fn ols_betas_feed_the_loadings() {
        let beta = [0.01, 1.1, 0.8, -0.6];
        let l = Loadings::from_ols(&beta).expect("finite");
        assert_eq!((l.market(), l.size(), l.value()), (1.1, 0.8, -0.6));
        assert_eq!(classify(&l), StyleBox::new(Size::Small, Style::Growth));
    }
}
