//! Study reproducibility (WS-G): re-runs the study pipeline and asserts
//! the committed manifest numbers.
//!
//! Two levels:
//! - the always-on test loads the committed 12-tape fixture subset
//!   (`tests/fixtures/study`, exported through tape-kit's codec) and
//!   compares the recomputed results with the manifest's
//!   `data.reproduction.results`, field by field, under the NS tolerance;
//!   it also verifies every fixture file's SHA-256 against the manifest.
//! - the `#[ignore]`d test does the same for the full 85-tape panel at
//!   `/fast/quant-data` against `data.results` and the panel hash.
//!
//! Native-only: reads fixture JSON from disk, which wasmtime's default
//! WASI p1 runner has no preopen for.
#![cfg(not(target_arch = "wasm32"))]

#[path = "../examples/study_etf_universe/io.rs"]
mod io;

use std::path::{Path, PathBuf};

use analytics_kit::study::{self, Panel, StudyConfig};
use serde_json::Value;
use tape_kit::Tape;

const MANIFEST: &str = "docs/studies/0001-etf-universe-drawdown-concentration.json";
const BENCHMARK: &str = "SPY";

fn manifest() -> Value {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(MANIFEST);
    let text = std::fs::read_to_string(&path).expect("committed study manifest");
    serde_json::from_str(&text).expect("manifest json")
}

fn load_tapes(dir: &Path) -> Vec<(String, Tape)> {
    let paths = io::tape_paths(dir, None).expect("tape paths");
    let mut tapes = Vec::new();
    for path in paths {
        let symbol = path
            .file_stem()
            .and_then(|stem| stem.to_str())
            .and_then(|stem| stem.strip_suffix("-1d"))
            .expect("SYMBOL-1d.json")
            .to_string();
        tapes.push((symbol, io::load_tape(&path).expect("tape")));
    }
    tapes
}

fn compute(panel: &io::LoadedPanel, factors: &[study::FactorObservation]) -> Value {
    let benchmark = panel
        .symbols
        .iter()
        .position(|symbol| symbol == BENCHMARK)
        .expect("benchmark in panel");
    let study_panel = Panel {
        symbols: &panel.symbols,
        closes: &panel.closes,
        dates: &panel.dates,
        benchmark,
    };
    study::compute(&study_panel, factors, &StudyConfig::default()).expect("study")
}

#[test]
fn fixture_reproduces_the_committed_manifest_numbers() {
    let manifest = manifest();
    assert_eq!(manifest["fmt"], "estate.data");
    assert_eq!(manifest["kind"], "quant.study.v1");
    let data = &manifest["data"];
    let fixture_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(
        data["reproduction"]["fixture_dir"]
            .as_str()
            .expect("fixture dir"),
    );

    // Input identity: every committed fixture file hashes to the
    // manifest value (the dataset hash field is real, not decorative).
    let paths = io::tape_paths(&fixture_dir, None).expect("fixture tapes");
    let hashes = io::sha256_map(&paths).expect("fixture hashes");
    let recorded = data["reproduction"]["inputs"]["sha256"]
        .as_object()
        .expect("recorded hashes");
    assert_eq!(hashes.len(), recorded.len());
    for (name, hash) in &hashes {
        assert_eq!(
            recorded.get(name).and_then(Value::as_str),
            Some(hash.as_str()),
            "{name}"
        );
    }

    // Numbers: same loader, same pipeline, same tolerance.
    let panel = io::build_panel(&load_tapes(&fixture_dir)).expect("fixture panel");
    assert_eq!(
        data["reproduction"]["inputs"]["panel_sha256"].as_str(),
        Some(panel.panel_sha256.as_str())
    );
    let factors = io::load_factors(&fixture_dir.join("ff-daily-slice.json"), &panel.dates)
        .expect("fixture factors");
    let results = compute(&panel, &factors);
    study::compare(&results, &data["reproduction"]["results"]).expect("committed numbers match");
}

/// Full-tape reproduction: same inputs, same numbers as `data.results`.
/// Ignored because it needs the 30G tape store, which CI does not have.
#[test]
#[ignore = "requires the real tape store at /fast/quant-data"]
fn full_tapes_reproduce_the_committed_manifest_numbers() {
    let manifest = manifest();
    let data = &manifest["data"];
    let root = Path::new(io::DATA_ROOT);
    let panel = io::build_panel(&load_tapes(&root.join("tapes"))).expect("full panel");
    assert_eq!(
        data["dataset"]["universe"]["panel_sha256"].as_str(),
        Some(panel.panel_sha256.as_str())
    );
    let factors =
        io::load_factors(&root.join("factors/ff-daily.json"), &panel.dates).expect("factors");
    let results = compute(&panel, &factors);
    study::compare(&results, &data["results"]).expect("committed full numbers match");
}
