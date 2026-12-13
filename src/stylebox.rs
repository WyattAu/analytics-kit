//! Style box (A-07): Morningstar-style 3x3 placement from factor
//! loadings, using terciles across the provided fund set.
//!
//! Relative placement, not absolute: a fund is "small" / "value"
//! relative to the other funds in the set. Bucket 0 = small/value,
//! 1 = mid/blend, 2 = large/growth.

use alloc::vec::Vec;

/// Compute the style cell `(size_bucket, value_bucket)` for each
/// loading pair. `smb_beta > 0` = small tilt; `hml_beta > 0` = value
/// tilt. Tercile breakpoints: <= lo → 0, >= hi → 2, else 1.
#[must_use]
pub fn style_cells(loadings: &[(f64, f64)]) -> Vec<(usize, usize)> {
    let mut smbs: Vec<f64> = loadings.iter().map(|l| l.0).collect();
    let mut hmls: Vec<f64> = loadings.iter().map(|l| l.1).collect();
    smbs.sort_by(|a, b| a.total_cmp(b));
    hmls.sort_by(|a, b| a.total_cmp(b));
    let n = loadings.len();
    let (smb_lo, smb_hi) = (smbs[n / 3], smbs[(2 * n) / 3]);
    let (hml_lo, hml_hi) = (hmls[n / 3], hmls[(2 * n) / 3]);
    loadings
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
        .collect()
}

/// Cell names for display: row-major `[size][value]`.
#[must_use]
pub fn cell_name(size: usize, value: usize) -> &'static str {
    const SIZE: [&str; 3] = ["small", "mid", "large"];
    const VALUE: [&str; 3] = ["value", "blend", "growth"];
    const NAMES: [[&str; 3]; 3] = [
        ["value-small", "blend-small", "growth-small"],
        ["value-mid", "blend-mid", "growth-mid"],
        ["value-large", "blend-large", "growth-large"],
    ];
    let _ = (SIZE, VALUE);
    NAMES[size.min(2)][value.min(2)]
}
