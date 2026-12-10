//! Linear algebra primitives (n x n): Gaussian elimination solve and
//! matrix inverse. Powers the frontier solver; shared by analytics
//! modules. No dependencies, `no_std` safe.

use alloc::vec;
use alloc::vec::Vec;

/// Solve `A x = b` in place: reduces the augmented system, returns x.
/// `a` is modified (destroyed). Returns None if singular to machine
/// precision.
///
/// # Errors
/// None — singularity is returned as `None`, not an error variant.
pub fn solve(a: &mut Vec<Vec<f64>>, b: &mut Vec<f64>) -> Option<Vec<f64>> {
    let k = b.len();
    for row in a.iter_mut() {
        if row.len() != k {
            return None;
        }
    }
    for i in 0..k {
        let piv = (i..k)
            .max_by(|r1, r2| a[*r1][i].abs().total_cmp(&a[*r2][i].abs()))
            .unwrap();
        if a[piv][i].abs() < 1e-14 {
            return None;
        }
        a.swap(i, piv);
        b.swap(i, piv);
        let pv = a[i][i];
        for r in 0..k {
            if r != i && a[r][i] != 0.0 {
                let f = a[r][i] / pv;
                for c in i..k {
                    a[r][c] -= f * a[i][c];
                }
                b[r] -= f * b[i];
            }
        }
    }
    Some(b.clone())
}

/// Matrix inverse via Gauss-Jordan. Returns None if singular.
#[must_use]
pub fn invert(m: &[Vec<f64>]) -> Option<Vec<Vec<f64>>> {
    let k = m.len();
    let mut a: Vec<Vec<f64>> = (0..k)
        .map(|r| {
            let mut row = m[r].clone();
            row.extend((0..k).map(|c| if r == c { 1.0 } else { 0.0 }));
            row
        })
        .collect();
    for col in 0..k {
        let piv = (col..k)
            .max_by(|r1, r2| a[*r1][col].abs().total_cmp(&a[*r2][col].abs()))
            .unwrap();
        if a[piv][col].abs() < 1e-14 {
            return None;
        }
        a.swap(col, piv);
        let pv = a[col][col];
        for c in col..2 * k {
            a[col][c] /= pv; // normalize the pivot row (was missing — the inverse was scaled garbage)
        }
        for r in 0..k {
            if r != col && a[r][col] != 0.0 {
                let f = a[r][col];
                for c in col..2 * k {
                    a[r][c] -= f * a[col][c];
                }
            }
        }
    }
    Some((0..k).map(|r| a[r][k..2 * k].to_vec()).collect())
}

/// Matrix × matrix.
#[must_use]
pub fn matmul(a: &[Vec<f64>], b: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let n = a.len();
    let m = b.first().map_or(0, Vec::len);
    let inner = b.len();
    let mut out = vec![vec![0.0; m]; n];
    for i in 0..n {
        for p in 0..inner {
            if a[i][p] == 0.0 {
                continue;
            }
            for j in 0..m {
                out[i][j] += a[i][p] * b[p][j];
            }
        }
    }
    out
}

/// Dot product of a vector with a matrix's columns (`w' Σ w` helpers).
#[must_use]
pub fn dot_mat(v: &[f64], m: &[Vec<f64>]) -> Vec<f64> {
    let n = v.len();
    let cols = m.first().map_or(0, Vec::len);
    let mut out = vec![0.0; cols];
    for (i, &vi) in v.iter().enumerate() {
        for (j, mij) in m[i].iter().enumerate().take(cols) {
            out[j] += vi * mij;
        }
    }
    out
}
