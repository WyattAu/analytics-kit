//! IO glue for the study runner and its reproducibility test: tape
//! loading through `tape-kit`, panel alignment, factor joining, and the
//! SHA-256 input identity of a study dataset.
//!
//! Both `examples/study_etf_universe/main.rs` and
//! `tests/study_reproducibility.rs` include this module
//! (`#[path = "../examples/study_etf_universe/io.rs"]` in the test), so
//! the numbers behind a committed study and the numbers the test
//! recomputes come from one loader and one pipeline
//! (`analytics_kit::study::compute`).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use analytics_kit::study::FactorObservation;
use serde_json::Value;
use sha2::{Digest, Sha256};
use tape_kit::Tape;

/// Data root holding the real tapes and factors.
pub const DATA_ROOT: &str = "/fast/quant-data";

/// Sorted tape paths under `dir`, optionally restricted to a symbol set.
pub fn tape_paths(dir: &Path, filter: Option<&[&str]>) -> Result<Vec<PathBuf>, String> {
    let entries = std::fs::read_dir(dir).map_err(|err| format!("{}: {err}", dir.display()))?;
    let mut paths = Vec::new();
    for entry in entries {
        let path = entry
            .map_err(|err| format!("{}: {err}", dir.display()))?
            .path();
        let is_tape = path
            .file_name()
            .and_then(|name| name.to_str())
            .is_some_and(|name| name.ends_with("-1d.json"));
        if !is_tape {
            continue;
        }
        let keep = filter.is_none_or(|symbols| {
            path.file_stem()
                .and_then(|stem| stem.to_str())
                .and_then(|stem| stem.strip_suffix("-1d"))
                .is_some_and(|symbol| symbols.contains(&symbol))
        });
        if keep {
            paths.push(path);
        }
    }
    paths.sort();
    Ok(paths)
}

/// Load one `quant.tape.v1` envelope.
pub fn load_tape(path: &Path) -> Result<Tape, String> {
    let text = std::fs::read_to_string(path).map_err(|err| format!("{}: {err}", path.display()))?;
    tape_kit::from_envelope_str(&text).map_err(|err| format!("{}: {err}", path.display()))
}

/// SHA-256 of a file's bytes, lowercase hex.
pub fn sha256_file(path: &Path) -> Result<String, String> {
    let bytes = std::fs::read(path).map_err(|err| format!("{}: {err}", path.display()))?;
    let digest = Sha256::digest(&bytes);
    let mut hex = String::with_capacity(64);
    for byte in digest {
        let _ = write!(hex, "{byte:02x}");
    }
    Ok(hex)
}

/// File name -> SHA-256 for every path, sorted by name.
pub fn sha256_map(paths: &[PathBuf]) -> Result<BTreeMap<String, String>, String> {
    let mut map = BTreeMap::new();
    for path in paths {
        let name = path
            .file_name()
            .and_then(|name| name.to_str())
            .ok_or_else(|| format!("{}: non-UTF-8 file name", path.display()))?
            .to_string();
        map.insert(name, sha256_file(path)?);
    }
    Ok(map)
}

/// An aligned close-price panel plus the hashes identifying it.
pub struct LoadedPanel {
    /// Symbols in the order the tapes were loaded (paths sorted).
    pub symbols: Vec<String>,
    /// Close prices in the price domain (`close / price_scale`).
    pub closes: Vec<Vec<f64>>,
    /// `YYYYMMDD` date keys from the bar open time (UTC).
    pub dates: Vec<i64>,
    /// SHA-256 over the canonical panel text.
    pub panel_sha256: String,
}

/// Align loaded tapes into a panel.
///
/// Every tape must share the exact timestamp grid: a panel is an
/// intersection-free, gap-free rectangle by construction, and a
/// mismatch is an error rather than a silent truncation.
pub fn build_panel(tapes: &[(String, Tape)]) -> Result<LoadedPanel, String> {
    let mut symbols = Vec::with_capacity(tapes.len());
    let mut closes = Vec::with_capacity(tapes.len());
    let mut grid: Vec<i64> = Vec::new();
    let mut dates: Vec<i64> = Vec::new();
    for (symbol, tape) in tapes {
        let scale = tape.meta.price_scale as f64;
        let candles = tape.candles();
        let stamps: Vec<i64> = candles.iter().map(|candle| candle.ts).collect();
        if grid.is_empty() {
            dates = stamps
                .iter()
                .map(|&ts| analytics_kit::study::civil_date(ts))
                .collect();
            grid = stamps;
        } else if stamps != grid {
            return Err(format!(
                "{symbol}: timestamp grid differs from the first tape"
            ));
        }
        symbols.push(symbol.clone());
        closes.push(
            candles
                .iter()
                .map(|candle| candle.close as f64 / scale)
                .collect(),
        );
    }
    if dates.is_empty() {
        return Err("no tapes".to_string());
    }
    let panel_sha256 = panel_sha256(&symbols, &closes, &dates);
    Ok(LoadedPanel {
        symbols,
        closes,
        dates,
        panel_sha256,
    })
}

/// SHA-256 over the canonical panel text: one line per point,
/// `SYMBOL YYYYMMDD <f64 bits, 16 hex digits>`, symbols in order and
/// dates ascending. Hashing the parsed values (not the file bytes)
/// makes the identity survive a re-serialization of the same data.
pub fn panel_sha256(symbols: &[String], closes: &[Vec<f64>], dates: &[i64]) -> String {
    let mut hasher = Sha256::new();
    for (symbol, series) in symbols.iter().zip(closes) {
        for (&date, &close) in dates.iter().zip(series) {
            hasher.update(symbol.as_bytes());
            hasher.update(b" ");
            hasher.update(date.to_string().as_bytes());
            hasher.update(b" ");
            hasher.update(format!("{:016x}", close.to_bits()).as_bytes());
            hasher.update(b"\n");
        }
    }
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(64);
    for byte in digest {
        let _ = write!(hex, "{byte:02x}");
    }
    hex
}

/// Read the Fama-French daily envelope and keep the dates in `dates`.
///
/// Values are stored in basis points (`9` = 0.09%) and returned as
/// decimals; the first row for a date wins.
pub fn load_factors(path: &Path, dates: &[i64]) -> Result<Vec<FactorObservation>, String> {
    let text = std::fs::read_to_string(path).map_err(|err| format!("{}: {err}", path.display()))?;
    let envelope: Value =
        serde_json::from_str(&text).map_err(|err| format!("{}: {err}", path.display()))?;
    let days = envelope["data"]["days"]
        .as_array()
        .ok_or_else(|| format!("{}: missing data.days", path.display()))?;
    let wanted: BTreeSet<i64> = dates.iter().copied().collect();
    let mut seen = BTreeSet::new();
    let mut observations = Vec::new();
    for day in days {
        let date = day["date"].as_i64().unwrap_or(0);
        if !wanted.contains(&date) || !seen.insert(date) {
            continue;
        }
        let value = |key: &str| day[key].as_f64().unwrap_or(0.0) / 10_000.0;
        observations.push(FactorObservation {
            date,
            mkt_rf: value("mkt_rf"),
            smb: value("smb"),
            hml: value("hml"),
            rf: value("rf"),
        });
    }
    observations.sort_by_key(|observation| observation.date);
    Ok(observations)
}
