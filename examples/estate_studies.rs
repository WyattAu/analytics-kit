//! Estate studies (G-01, G-03) computed with the shipped analytics.
//!
//! G-03 factor exposure of core ETFs: Fama-French 3-factor regression
//! of daily excess returns over the common window, per ETF.
//! G-01 sector concentration: HHI across the ETF database's sector
//! allocations, for every fund.
//!
//! Usage (from the dev tree; reads /fast/quant-data):
//!   cargo run --features json --example estate_studies -- \
//!     /fast/quant-data /path/to/etf-database.json

use analytics_kit::concentration::hhi;
use analytics_kit::factor_regression::{regress, RegressionRow};
use std::collections::BTreeMap;

const SCALE: f64 = 1e8;

fn load_tape(root: &str, sym: &str) -> BTreeMap<i64, f64> {
    let path = format!("{root}/tapes/{sym}-1d.json");
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let v: serde_json::Value = serde_json::from_str(&text).expect("tape json");
    let mut out = BTreeMap::new();
    for c in v["data"]["candles"].as_array().expect("candles") {
        let ts = c["ts"].as_i64().expect("ts");
        let close = c["c"].as_i64().expect("c") as f64 / SCALE;
        out.insert(ts, close);
    }
    out
}

fn ymd(ms: i64) -> i64 {
    // unix ms -> YYYYMMDD (UTC) via days-since-epoch civil math
    let days = ms.div_euclid(86_400_000);
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (if m <= 2 { y + 1 } else { y }) * 10_000 + m * 100 + d
}

fn ff_window(root: &str, n: usize) -> Vec<(i64, f64, f64, f64, f64)> {
    // (date, mkt_rf, smb, hml, rf) in decimal
    let text = std::fs::read_to_string(format!("{root}/factors/ff-daily.json")).expect("ff");
    let v: serde_json::Value = serde_json::from_str(&text).expect("ff json");
    let days = v["data"]["days"].as_array().expect("days");
    days.iter()
        .rev()
        .take(n)
        .map(|d| {
            (
                d["date"].as_i64().unwrap(),
                d["mkt_rf"].as_i64().unwrap() as f64 / 10000.0,
                d["smb"].as_i64().unwrap() as f64 / 10000.0,
                d["hml"].as_i64().unwrap() as f64 / 10000.0,
                d["rf"].as_i64().unwrap() as f64 / 10000.0,
            )
        })
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let root = args.get(1).cloned().unwrap_or_else(|| "/fast/quant-data".into());
    let db_path = args.get(2).cloned().unwrap_or_else(|| "etf-database.json".into());

    // ---------------- G-03: factor exposure of core ETFs ----------------
    let window = ff_window(&root, 60);
    let window_dates: BTreeMap<i64, (f64, f64, f64, f64)> =
        window.iter().map(|&(d, m, s, h, r)| (d, (m, s, h, r))).collect();
    let etfs = ["SPY", "QQQ", "IWM", "DIA", "VTI", "GLD", "TLT", "AGG"];
    println!("# G-03 Factor exposure of core ETFs (FF 3-factor, 60d)\n");
    println!("| ETF | alpha (bp/d) | beta_mkt | beta_smb | beta_hml | R2 | n |");
    println!("|---|---|---|---|---|---|---|");
    for sym in etfs {
        let tape = load_tape(&root, sym);
        let mut rows = Vec::new();
        let mut prev: Option<(i64, f64)> = None;
        for (&ts, &px) in &tape {
            if let Some((_pts, ppx)) = prev {
                let d = ymd(ts);
                if let Some(&(mkt, smb, hml, rf)) = window_dates.get(&d) {
                    let ret = px / ppx - 1.0;
                    rows.push(RegressionRow { date: d, y: ret - rf, mkt, smb, hml });
                }
            }
            prev = Some((ts, px));
        }
        match regress(&rows) {
            Ok(r) => println!(
                "| {sym} | {:.2} | {:.3} | {:.3} | {:.3} | {:.3} | {} |",
                r.beta[0] * 1e4, r.beta[1], r.beta[2], r.beta[3], r.r2, r.n
            ),
            Err(e) => println!("| {sym} | regression failed: {e:?} |"),
        }
    }

    // ---------------- G-01: sector concentration (HHI) ----------------
    let text = std::fs::read_to_string(&db_path).unwrap_or_else(|e| panic!("{db_path}: {e}"));
    let db: serde_json::Value = serde_json::from_str(&text).expect("etf db");
    let mut rows: Vec<(String, i64)> = Vec::new();
    for e in db.as_array().expect("array") {
        let ticker = e["ticker"].as_str().unwrap_or("?").to_string();
        let alloc = e["sector_allocation"].as_object();
        let Some(alloc) = alloc else { continue };
        let total: f64 = alloc.values().filter_map(|v| v.as_f64()).sum();
        if total <= 0.0 {
            continue;
        }
        // weights as bp summing to exactly 10000 (normalise; some funds round to 99.x)
        let mut bps: Vec<i64> = alloc
            .values()
            .filter_map(|v| v.as_f64())
            .map(|w| (w / total * 10_000.0).round() as i64)
            .collect();
        let sum: i64 = bps.iter().sum();
        if let Some(first) = bps.first_mut() {
            *first += 10_000 - sum;
        }
        if let Ok(h) = hhi(&bps) {
            rows.push((ticker, h));
        }
    }
    rows.sort_by_key(|r| r.1);
    println!("\n# G-01 Sector concentration across the ETF database ({} funds)\n", rows.len());
    println!("- most diversified (lowest HHI): {}", rows.iter().take(5)
        .map(|(t, h)| format!("{t} {h}")).collect::<Vec<_>>().join(", "));
    println!("- most concentrated (highest HHI): {}", rows.iter().rev().take(5)
        .map(|(t, h)| format!("{t} {h}")).collect::<Vec<_>>().join(", "));
    let median = rows[rows.len() / 2].1;
    println!("- median HHI: {median} bp^2 ({:.0} on the pct^2 scale; DOJ: >2500 highly concentrated)", median as f64 / 1e4);
    println!("- funds above the DOJ 2500 threshold: {}", rows.iter().filter(|(_, h)| *h > 25_000_000).count());
}
