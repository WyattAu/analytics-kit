//! Factor regression (A-03): Fama-French 3-factor OLS.
//!
//! Regresses asset excess returns on `[1, Mkt-RF, SMB, HML]` and
//! reports alpha, betas, standard errors, t-statistics, and R².
//! Pure-Rust Gaussian elimination with partial pivoting — no matrix
//! dependency, `no_std` safe.
//!
//! Golden fixtures: `tests/fixtures/factor-regression-*.json` carry an
//! independent Python reference (exact-recovery synthetic + real SPY
//! window) with a 1e-10 tolerance.

use alloc::vec;
use alloc::vec::Vec;

/// One regression row: aligned excess-return observation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RegressionRow {
    /// `YYYYMMDD` date key.
    pub date: i64,
    /// Asset return minus risk-free (decimal).
    pub y: f64,
    /// Market excess return (Mkt-RF, decimal).
    pub mkt: f64,
    /// Size factor (SMB, decimal).
    pub smb: f64,
    /// Value factor (HML, decimal).
    pub hml: f64,
}

/// Ordinary least squares result.
#[derive(Debug, Clone, PartialEq)]
pub struct OlsResult {
    /// Coefficients `[alpha, beta_mkt, beta_smb, beta_hml]`.
    pub beta: [f64; 4],
    /// Standard errors of the coefficients.
    pub se: [f64; 4],
    /// t-statistics (`beta / se`).
    pub tstats: [f64; 4],
    /// Coefficient of determination.
    pub r2: f64,
    /// Observation count.
    pub n: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RegressionError {
    /// Fewer rows than parameters (need >= 4).
    TooFewRows,
    /// The design matrix is singular (collinear factors).
    Singular,
}

/// Solve `A x = b` (square, k x k) by Gaussian elimination with
/// partial pivoting. Returns None if singular to machine precision.
fn solve(a: &mut [Vec<f64>], k: usize) -> Option<Vec<f64>> {
    for col in 0..k {
        let piv = (col..k)
            .max_by(|r1, r2| a[*r1][col].abs().total_cmp(&a[*r2][col].abs()))
            .unwrap();
        if a[piv][col].abs() < 1e-14 {
            return None;
        }
        a.swap(col, piv);
        let pv = a[col][col];
        for r in 0..k {
            if r != col && a[r][col] != 0.0 {
                let factor = a[r][col] / pv;
                for c in col..=k {
                    a[r][c] -= factor * a[col][c];
                }
            }
        }
    }
    Some((0..k).map(|i| a[i][k] / a[i][i]).collect())
}

fn invert_diagonals(xtx: &[Vec<f64>], k: usize) -> Option<Vec<f64>> {
    let mut diags = Vec::with_capacity(k);
    for i in 0..k {
        let mut a: Vec<Vec<f64>> = (0..k)
            .map(|r| {
                let mut row = xtx[r].clone();
                row.resize(k + 1, 0.0);
                row[k] = if r == i { 1.0 } else { 0.0 };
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
            for r in 0..k {
                if r != col && a[r][col] != 0.0 {
                    let factor = a[r][col] / pv;
                    for c in col..=k {
                        a[r][c] -= factor * a[col][c];
                    }
                }
            }
        }
        diags.push(a[i][k]);
    }
    Some(diags)
}

/// Run the 3-factor OLS over aligned rows.
///
/// # Errors
/// [`RegressionError::TooFewRows`] if `rows.len() < 4`;
/// [`RegressionError::Singular`] if the factors are collinear.
pub fn regress(rows: &[RegressionRow]) -> Result<OlsResult, RegressionError> {
    let n = rows.len();
    if n < 4 {
        return Err(RegressionError::TooFewRows);
    }
    let k = 4usize;
    let mut xtx = vec![vec![0.0; k]; k];
    let mut xty = vec![0.0; k];
    for r in rows {
        let x = [1.0, r.mkt, r.smb, r.hml];
        for i in 0..k {
            xty[i] += x[i] * r.y;
            for j in 0..k {
                xtx[i][j] += x[i] * x[j];
            }
        }
    }
    let mut a: Vec<Vec<f64>> = (0..k)
        .map(|i| {
            let mut row = xtx[i].clone();
            row.push(xty[i]);
            row
        })
        .collect();
    let beta_vec = solve(&mut a, k).ok_or(RegressionError::Singular)?;

    let y_mean: f64 = rows.iter().map(|r| r.y).sum::<f64>() / n as f64;
    let mut tss = 0.0;
    let mut rss = 0.0;
    for r in rows {
        let x = [1.0, r.mkt, r.smb, r.hml];
        let yhat: f64 = beta_vec.iter().zip(x).map(|(b, xi)| b * xi).sum();
        let dy = r.y - y_mean;
        tss += dy * dy;
        let ry = r.y - yhat;
        rss += ry * ry;
    }
    let dof = n - k;
    let s2 = if dof > 0 { rss / dof as f64 } else { 0.0 };
    let diags = invert_diagonals(&xtx, k).ok_or(RegressionError::Singular)?;
    let mut beta = [0.0; 4];
    let mut se = [0.0; 4];
    let mut tstats = [0.0; 4];
    for i in 0..k {
        beta[i] = beta_vec[i];
        se[i] = crate::fm::sqrt(diags[i] * s2);
        tstats[i] = if se[i] > 0.0 { beta[i] / se[i] } else { 0.0 };
    }
    let r2 = if tss > 0.0 { 1.0 - rss / tss } else { 1.0 };
    Ok(OlsResult {
        beta,
        se,
        tstats,
        r2,
        n,
    })
}
