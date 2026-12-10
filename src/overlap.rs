//! Holdings overlap (A-11): how much do two funds hold in common?
//!
//! - **Jaccard** on ticker sets: shared / union (set overlap).
//! - **Weighted overlap**: sum of min(weight_a, weight_b) over shared
//!   tickers (the actively-shared weight — a fund pair holding the
//!   same 30% of weights in common scores 30%).

use alloc::collections::BTreeMap;
use alloc::string::String;

/// Jaccard index of the two holdings ticker sets (0..1).
#[must_use]
pub fn jaccard(a: &BTreeMap<String, f64>, b: &BTreeMap<String, f64>) -> f64 {
    let union = a.keys().filter(|t| !b.contains_key(*t)).count() + b.len();
    let shared = a.keys().filter(|t| b.contains_key(*t)).count();
    if union == 0 {
        return 0.0;
    }
    shared as f64 / union as f64
}

/// Sum of min(weight_a, weight_b) over shared tickers (percent).
#[must_use]
pub fn weighted_overlap(a: &BTreeMap<String, f64>, b: &BTreeMap<String, f64>) -> f64 {
    a.iter()
        .filter_map(|(t, &wa)| b.get(t).map(|&wb| wa.min(wb)))
        .sum()
}
