//! Portfolio analytics: the quant workshop math core.
//!
//! Currently: [`drawdown`] (max drawdown, underwater series, recovery
//! index) and [`concentration`] (Herfindahl-Hirschman Index on
//! basis-point weights). Each function is golden-fixture validated
//! (the N-02 pattern: reference values computed by an independent
//! implementation, compared exactly or within documented tolerance).
//!
//! Representation policy (N-01): returns/ratios are `f64` (documented
//! tolerance); weights are **basis points in i64** (integer, exact).

#![cfg_attr(not(feature = "std"), no_std)]
extern crate alloc;

// no_std float intrinsics (core has none): std delegates to the
// native methods, no_std uses libm.
#[cfg(not(feature = "std"))]
pub(crate) mod fm {
    pub fn sqrt(x: f64) -> f64 {
        libm::sqrt(x)
    }
    pub fn ln(x: f64) -> f64 {
        libm::log(x)
    }
    pub fn powf(x: f64, y: f64) -> f64 {
        libm::pow(x, y)
    }
}
#[cfg(feature = "std")]
pub(crate) mod fm {
    pub fn sqrt(x: f64) -> f64 {
        x.sqrt()
    }
    pub fn ln(x: f64) -> f64 {
        x.ln()
    }
    pub fn powf(x: f64, y: f64) -> f64 {
        x.powf(y)
    }
}

/// Drawdown analytics.
pub mod drawdown {
    use alloc::vec::Vec;
    /// One underwater point: the drawdown fraction vs the running peak.
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct UnderwaterPoint {
        pub index: usize,
        /// (price - running_peak) / running_peak — in `[-1.0, 0.0]`.
        pub fraction: f64,
    }

    /// Full drawdown analysis over a price/NAV series.
    #[derive(Debug, Clone, PartialEq)]
    pub struct Drawdown {
        /// Worst (price - peak)/peak over the series.
        pub max_drawdown: f64,
        /// Index of the trough (where max_drawdown occurs).
        pub trough_index: usize,
        /// Index where the price recovers the prior peak, if it did.
        pub recovery_index: Option<usize>,
        /// The full underwater series.
        pub underwater: Vec<UnderwaterPoint>,
    }

    /// Compute drawdown analytics over a price/NAV series.
    ///
    /// # Panics
    /// Never. A series with a zero or negative first value yields
    /// `fraction = 0.0` for those points (undefined ratios are not
    /// invented).
    #[must_use]
    pub fn analyze(prices: &[f64]) -> Drawdown {
        let mut peak = prices.first().copied().unwrap_or(0.0);
        let mut underwater = Vec::with_capacity(prices.len());
        let mut max_drawdown = 0.0f64;
        let mut trough_index = 0usize;
        let mut peak_at_trough = peak;
        for (i, &p) in prices.iter().enumerate() {
            if p > peak {
                peak = p;
            }
            let fraction = if peak > 0.0 { (p - peak) / peak } else { 0.0 };
            if fraction < max_drawdown {
                max_drawdown = fraction;
                trough_index = i;
                peak_at_trough = peak;
            }
            underwater.push(UnderwaterPoint { index: i, fraction });
        }
        // Recovery of the max-DD episode: first index after the trough
        // where the price regains the peak that preceded the trough.
        // Two-pass — correct for multi-peak series (a new high before
        // the max trough is not a recovery of it).
        let mut recovery_index = None;
        if max_drawdown < 0.0 {
            for (i, &p) in prices.iter().enumerate().skip(trough_index + 1) {
                if p >= peak_at_trough {
                    recovery_index = Some(i);
                    break;
                }
            }
        }
        Drawdown {
            max_drawdown,
            trough_index,
            recovery_index,
            underwater,
        }
    }
}

pub mod attribution;
pub mod factor_regression;
pub mod frontier;
pub mod linalg;
pub mod momentum;
pub mod overlap;
pub mod stress;
pub mod stylebox;
pub mod tail;

/// Golden-fixture harness (N-02): record, replay, and conformance
/// reporting. Requires the `json` feature.
#[cfg(feature = "json")]
pub mod fixtures;

// omega analytics live in the tail module (threshold-based); re-exported
// at the crate root for the documented paths.
pub use tail::{omega_ratio, omega_surface, probit};

/// Rolling performance analytics (A-04).
pub mod rolling {
    use alloc::vec::Vec;
    /// Rolling single-factor beta over `window` observations:
    /// cov(asset, benchmark) / var(benchmark). One output per full
    /// window (length = n - window + 1).
    #[must_use]
    pub fn rolling_beta(asset: &[f64], benchmark: &[f64], window: usize) -> Vec<f64> {
        rolling_metric(asset, benchmark, window, |act, ben| {
            let ma = mean(act);
            let mb = mean(ben);
            let mut cov = 0.0;
            let mut var = 0.0;
            for j in 0..act.len() {
                cov += (act[j] - ma) * (ben[j] - mb);
                var += (ben[j] - mb) * (ben[j] - mb);
            }
            if var > 0.0 {
                cov / var
            } else {
                0.0
            }
        })
    }

    /// Annualised tracking error per window (std of active returns,
    /// sqrt(252) annualisation).
    #[must_use]
    pub fn rolling_tracking_error(asset: &[f64], benchmark: &[f64], window: usize) -> Vec<f64> {
        rolling_metric(asset, benchmark, window, |act, ben| {
            let act: Vec<f64> = act.iter().zip(ben).map(|(&a, &b)| a - b).collect();
            let m = mean(&act);
            let sd = crate::fm::sqrt(
                act.iter().map(|d| (d - m) * (d - m)).sum::<f64>() / act.len() as f64,
            );
            sd * crate::fm::sqrt(252.0)
        })
    }

    /// Annualised information ratio per window (mean active / std
    /// active, sqrt(252) annualisation; 0 when std is 0).
    #[must_use]
    pub fn rolling_information_ratio(asset: &[f64], benchmark: &[f64], window: usize) -> Vec<f64> {
        rolling_metric(asset, benchmark, window, |act, ben| {
            let act: Vec<f64> = act.iter().zip(ben).map(|(&a, &b)| a - b).collect();
            let m = mean(&act);
            let sd = crate::fm::sqrt(
                act.iter().map(|d| (d - m) * (d - m)).sum::<f64>() / act.len() as f64,
            );
            if sd > 0.0 {
                m * crate::fm::sqrt(252.0) / sd
            } else {
                0.0
            }
        })
    }

    fn mean(v: &[f64]) -> f64 {
        v.iter().sum::<f64>() / v.len() as f64
    }

    fn rolling_metric(
        asset: &[f64],
        benchmark: &[f64],
        window: usize,
        f: impl Fn(&[f64], &[f64]) -> f64,
    ) -> Vec<f64> {
        assert_eq!(asset.len(), benchmark.len(), "series must be equal length");
        let mut out = Vec::new();
        if asset.len() >= window {
            for i in 0..=asset.len() - window {
                out.push(f(&asset[i..i + window], &benchmark[i..i + window]));
            }
        }
        out
    }
}

/// Concentration analytics.
pub mod concentration {
    /// Herfindahl-Hirschman Index over basis-point weights.
    ///
    /// HHI = sum of squared weights. Weights must sum to `10_000`
    /// (100% in bp); the sum is validated. DOJ thresholds: >2500
    /// highly concentrated, 1500-2500 moderate.
    ///
    /// # Errors
    /// [`ConcentrationError::WeightsDoNotSum`] if the weights do not
    /// sum to 10_000 bp; [`ConcentrationError::NegativeWeight`] on a
    /// negative entry.
    pub fn hhi(weights_bp: &[i64]) -> Result<i64, ConcentrationError> {
        let total: i64 = weights_bp
            .iter()
            .try_fold(0i64, |acc, &w| acc.checked_add(w))
            .ok_or(ConcentrationError::WeightsDoNotSum)?;
        if total != 10_000 {
            return Err(ConcentrationError::WeightsDoNotSum);
        }
        for &w in weights_bp {
            if w < 0 {
                return Err(ConcentrationError::NegativeWeight);
            }
        }
        weights_bp
            .iter()
            .try_fold(0i64, |acc, &w| acc.checked_add(w.checked_mul(w)?))
            .ok_or(ConcentrationError::WeightsDoNotSum)
    }

    /// Concentration error variants.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum ConcentrationError {
        WeightsDoNotSum,
        NegativeWeight,
    }

    impl core::fmt::Display for ConcentrationError {
        fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
            match self {
                Self::WeightsDoNotSum => write!(f, "weights must sum to 10000bp"),
                Self::NegativeWeight => write!(f, "negative weight"),
            }
        }
    }

    #[cfg(feature = "std")]
    impl std::error::Error for ConcentrationError {}
}
