//! Study runner for quant WS-G study #1: drawdown, concentration and
//! market beta in the 85-ETF universe.
//!
//! ```text
//! cargo run --example study_etf_universe -- \
//!     --manifest docs/studies/0001-etf-universe-drawdown-concentration.json \
//!     --report docs/studies/0001-etf-universe-drawdown-concentration.md
//! cargo run --example study_etf_universe -- --export-fixture tests/fixtures/study
//! ```
//!
//! Reads `/fast/quant-data` (override with `--data-root`), loads the daily
//! tapes through `tape-kit`, runs [`analytics_kit::study::compute`], and
//! writes the `quant.study.v1` manifest plus the markdown article. The
//! manifest's `updatedAt` is pinned to the end of the data window, so a
//! re-run over unchanged inputs regenerates the same bytes.

mod io;
mod report;

use std::path::{Path, PathBuf};

use analytics_kit::study::{self, Panel, StudyConfig};
use serde_json::{json, Value};
use tape_kit::Tape;

const STUDY_ID: &str = "STUDY-0001";
const STUDY_SLUG: &str = "etf-universe-drawdown-concentration";
const BENCHMARK: &str = "SPY";
/// Trading days committed to the fixture subset.
const FIXTURE_DAYS: usize = 260;

/// Symbols committed to the fixture subset: the benchmark plus a mix of
/// equity, sector, international, bond and commodity ETFs.
const FIXTURE_SYMBOLS: [&str; 12] = [
    "SPY", "QQQ", "IWM", "EFA", "EEM", "GLD", "TLT", "HYG", "LQD", "XLF", "XLK", "XLRE",
];

/// Fixed `updatedAt` stamped into exported fixture envelopes so that a
/// re-export is byte-identical.
const FIXTURE_NOW: &str = "2026-12-22T00:00:00Z";

const QUESTION: &str = "How did drawdown depth, cross-sectional concentration and market beta co-move across the 85-ETF universe over the taped window (2021-12-10 to 2026-12-09)?";

fn main() {
    if let Err(err) = run() {
        eprintln!("study: {err}");
        std::process::exit(1);
    }
}

struct Options {
    data_root: PathBuf,
    fixture_dir: PathBuf,
    manifest: Option<PathBuf>,
    report: Option<PathBuf>,
    export_fixture: bool,
}

fn parse_args() -> Result<Options, String> {
    let mut options = Options {
        data_root: PathBuf::from(io::DATA_ROOT),
        fixture_dir: PathBuf::from("tests/fixtures/study"),
        manifest: None,
        report: None,
        export_fixture: false,
    };
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut value = || args.next().ok_or_else(|| format!("{arg} needs a value"));
        match arg.as_str() {
            "--data-root" => options.data_root = PathBuf::from(value()?),
            "--fixture-dir" => options.fixture_dir = PathBuf::from(value()?),
            "--manifest" => options.manifest = Some(PathBuf::from(value()?)),
            "--report" => options.report = Some(PathBuf::from(value()?)),
            "--export-fixture" => options.export_fixture = true,
            other => return Err(format!("unknown argument `{other}`")),
        }
    }
    Ok(options)
}

fn run() -> Result<(), String> {
    let options = parse_args()?;
    if options.export_fixture {
        export_fixture(&options)?;
    }
    let manifest = build_manifest(&options)?;
    let article = report::render(&manifest["data"]["results"]);
    let manifest_text = format!(
        "{}\n",
        serde_json::to_string_pretty(&manifest).map_err(|err| err.to_string())?
    );
    match &options.manifest {
        Some(path) => write_file(path, &manifest_text)?,
        None => print!("{manifest_text}"),
    }
    match &options.report {
        Some(path) => write_file(path, &article)?,
        None => print!("{article}"),
    }
    Ok(())
}

fn write_file(path: &Path, contents: &str) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|err| format!("{}: {err}", parent.display()))?;
    }
    std::fs::write(path, contents).map_err(|err| format!("{}: {err}", path.display()))
}

/// Export the small fixture subset through tape-kit's codec: the first
/// [`FIXTURE_DAYS`] bars of each [`FIXTURE_SYMBOLS`] tape plus the
/// Fama-French rows of that window. Fixed metadata timestamps keep a
/// re-export byte-identical.
fn export_fixture(options: &Options) -> Result<(), String> {
    let symbols: Vec<&str> = FIXTURE_SYMBOLS.to_vec();
    let tape_dir = options.data_root.join("tapes");
    let paths = io::tape_paths(&tape_dir, Some(symbols.as_slice()))?;
    if paths.len() != FIXTURE_SYMBOLS.len() {
        return Err(format!(
            "expected {} fixture tapes, found {}",
            FIXTURE_SYMBOLS.len(),
            paths.len()
        ));
    }
    std::fs::create_dir_all(&options.fixture_dir)
        .map_err(|err| format!("{}: {err}", options.fixture_dir.display()))?;
    let mut start = 0i64;
    let mut end = 0i64;
    for path in &paths {
        let tape = io::load_tape(path)?;
        let sliced = slice_tape(&tape, FIXTURE_DAYS)?;
        let candles = sliced.candles();
        let first = candles.first().ok_or("empty tape")?.ts;
        let last = candles.last().ok_or("empty tape")?.ts;
        start = if start == 0 {
            study::civil_date(first)
        } else {
            start.min(study::civil_date(first))
        };
        end = end.max(study::civil_date(last));
        let text =
            tape_kit::to_envelope_string(&sliced, FIXTURE_NOW).map_err(|err| err.to_string())?;
        let name = path
            .file_name()
            .and_then(|name| name.to_str())
            .ok_or("non-UTF-8 tape name")?;
        write_file(&options.fixture_dir.join(name), &text)?;
    }
    let factors = options.data_root.join("factors/ff-daily.json");
    let text =
        std::fs::read_to_string(&factors).map_err(|err| format!("{}: {err}", factors.display()))?;
    let mut envelope: Value = serde_json::from_str(&text).map_err(|err| err.to_string())?;
    let days = envelope
        .pointer_mut("/data/days")
        .and_then(Value::as_array_mut)
        .ok_or("factors envelope has no data.days")?;
    days.retain(|day| {
        day["date"]
            .as_i64()
            .is_some_and(|date| (start..=end).contains(&date))
    });
    envelope["updatedAt"] = Value::from(FIXTURE_NOW);
    let text = serde_json::to_string(&envelope).map_err(|err| err.to_string())?;
    write_file(&options.fixture_dir.join("ff-daily-slice.json"), &text)
}

/// The committed study manifest: dataset identity, method, full results,
/// and the fixture reproduction results.
fn build_manifest(options: &Options) -> Result<Value, String> {
    let tape_dir = options.data_root.join("tapes");
    let paths = io::tape_paths(&tape_dir, None)?;
    let tapes = load_tapes(&paths)?;
    let panel = io::build_panel(&tapes)?;
    let factors_path = options.data_root.join("factors/ff-daily.json");
    let factors = io::load_factors(&factors_path, &panel.dates)?;
    let results = compute(&panel, &factors)?;
    let dataset_hashes = io::sha256_map(&paths)?;

    let fixture_paths = io::tape_paths(&options.fixture_dir, None)?;
    let fixture_tapes = load_tapes(&fixture_paths)?;
    let fixture_panel = io::build_panel(&fixture_tapes)?;
    let fixture_factors_path = options.fixture_dir.join("ff-daily-slice.json");
    let fixture_factors = io::load_factors(&fixture_factors_path, &fixture_panel.dates)?;
    let fixture_results = compute(&fixture_panel, &fixture_factors)?;
    let fixture_hashes = io::sha256_map(&fixture_paths)?;

    let end_date = results["universe"]["end_date"].as_i64().unwrap_or(0);
    let factors_sha256 = io::sha256_file(&factors_path)?;
    let data = json!({
        "article": format!("docs/studies/0001-{STUDY_SLUG}.md"),
        "dataset": {
            "factors": {
                "file": "factors/ff-daily.json",
                "kind": "quant.factors.v1",
                "sha256": factors_sha256,
            },
            "root": options.data_root.display().to_string(),
            "universe": {
                "files": dataset_hashes.len(),
                "kind": "quant.tape.v1",
                "panel_sha256": panel.panel_sha256,
                "pattern": "tapes/*-1d.json",
                "sha256": dataset_hashes,
            },
        },
        "id": STUDY_ID,
        "method": {
            "code": [
                "src/study.rs (analytics_kit::study::compute)",
                "examples/study_etf_universe (loader + manifest + article)",
            ],
            "hhi_weights": "|daily return| shares, largest-remainder rounded to exactly 10000 bp, ties by symbol order",
            "ordering": "symbols lexicographic, dates ascending, every sum in that order, single thread",
            "percentiles": "linear interpolation at rank p*(n-1) over ascending order statistics (numpy default)",
            "seeds": "none: the pipeline is deterministic (no sampling, no threads, no hash maps)",
            "tolerance": {
                "f64": "|actual - expected| <= 1e-12 + 1e-12 * |expected| (NS-20/21)",
                "integers": "exact",
            },
        },
        "program": "WS-G",
        "question": QUESTION,
        "reproduction": {
            "fixture_dir": options.fixture_dir.display().to_string(),
            "inputs": {
                "files": fixture_hashes.len(),
                "panel_sha256": fixture_panel.panel_sha256,
                "sha256": fixture_hashes,
            },
            "results": fixture_results,
        },
        "results": results,
        "roadmap": ["G-01"],
        "slug": STUDY_SLUG,
        "title": "Drawdown, concentration and market beta in the 85-ETF universe",
    });
    Ok(json!({
        "fmt": "estate.data",
        "ver": 1,
        "kind": "quant.study.v1",
        "updatedAt": format!("{}T00:00:00Z", iso_date(end_date)),
        "data": data,
    }))
}

fn load_tapes(paths: &[PathBuf]) -> Result<Vec<(String, Tape)>, String> {
    let mut tapes = Vec::with_capacity(paths.len());
    for path in paths {
        let symbol = path
            .file_stem()
            .and_then(|stem| stem.to_str())
            .and_then(|stem| stem.strip_suffix("-1d"))
            .ok_or_else(|| format!("{}: not a SYMBOL-1d.json tape", path.display()))?
            .to_string();
        tapes.push((symbol, io::load_tape(path)?));
    }
    Ok(tapes)
}

fn compute(panel: &io::LoadedPanel, factors: &[study::FactorObservation]) -> Result<Value, String> {
    let benchmark = panel
        .symbols
        .iter()
        .position(|symbol| symbol == BENCHMARK)
        .ok_or_else(|| format!("benchmark {BENCHMARK} missing"))?;
    let study_panel = Panel {
        symbols: &panel.symbols,
        closes: &panel.closes,
        dates: &panel.dates,
        benchmark,
    };
    study::compute(&study_panel, factors, &StudyConfig::default()).map_err(|err| err.to_string())
}

/// `YYYYMMDD` integer to `YYYY-MM-DD` text (pure formatting, no calendar
/// arithmetic).
fn iso_date(date: i64) -> String {
    format!(
        "{:04}-{:02}-{:02}",
        date / 10_000,
        date / 100 % 100,
        date % 100
    )
}

/// The first `days` candles of a tape, with the same metadata.
fn slice_tape(tape: &Tape, days: usize) -> Result<Tape, String> {
    let candles = tape
        .candles()
        .get(..days.min(tape.candles().len()))
        .ok_or_else(|| "slice out of range".to_string())?;
    Tape::new(tape.meta.clone(), candles.to_vec()).map_err(|err| err.to_string())
}
