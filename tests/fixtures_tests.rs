//! Golden-fixture tests (N-02): the expected values were computed by
//! an independent reference implementation (python), stored as
//! estate.data fixture envelopes, and compared here.
//!
//! Native-only: reads fixture JSON from disk, which wasmtime's default
//! WASI p1 runner has no preopen for (io-lanes 2026-12-13).
#![cfg(not(target_arch = "wasm32"))]

use std::path::PathBuf;

use serde_json::json;

use analytics_kit::factor_regression::{regress, RegressionRow};
use analytics_kit::frontier;
use analytics_kit::overlap;
use analytics_kit::rolling;
use analytics_kit::stylebox;
use analytics_kit::tail;

fn fixture(name: &str) -> serde_json::Value {
    let mut p = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    p.push("tests/fixtures");
    p.push(name);
    serde_json::from_str(&std::fs::read_to_string(p).expect("fixture")).expect("fixture json")
}

fn rows_from(fx: &serde_json::Value) -> Vec<RegressionRow> {
    fx["data"]["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| RegressionRow {
            date: r["date"].as_i64().unwrap(),
            y: r["y"].as_f64().unwrap(),
            mkt: r["mkt"].as_f64().unwrap(),
            smb: r["smb"].as_f64().unwrap(),
            hml: r["hml"].as_f64().unwrap(),
        })
        .collect()
}

#[test]
fn overlap_matrix_replays_golden_fixture() {
    // N-02 harness path: the matrices in overlap-matrix.json come from
    // examples/overlap_reference.py (an independent implementation,
    // NS-27) over a subset of the real 89-ETF universe.
    use analytics_kit::fixtures::Fixture as HarnessFixture;
    let mut p = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    p.push("tests/fixtures/overlap-matrix.json");
    let fx = HarnessFixture::from_json_str(&std::fs::read_to_string(p).expect("fixture"))
        .expect("envelope");
    let report = fx
        .replay(|input| {
            let portfolios: Vec<overlap::Holdings> = input["portfolios"]
                .as_array()
                .expect("portfolios array")
                .iter()
                .map(|p| {
                    p["holdings"]
                        .as_object()
                        .expect("holdings object")
                        .iter()
                        .map(|(t, w)| (t.clone(), w.as_f64().expect("weight")))
                        .collect()
                })
                .collect();
            let weighted = overlap::overlap_matrix(&portfolios)?;
            let jac = overlap::jaccard_matrix(&portfolios)?;
            Ok::<serde_json::Value, overlap::OverlapError>(json!({
                "weighted": weighted.as_slice(),
                "jaccard": jac.as_slice(),
            }))
        })
        .expect("replay");
    assert!(
        report.is_fully_conformant(),
        "{report}: {:#?}",
        report.mismatches()
    );
    assert!(report.cases() >= 5, "{report}");
}

#[test]
fn drawdown_matches_golden_fixture() {
    let fx = fixture("drawdown-basic.json");
    let prices: Vec<f64> = fx["data"]["input_prices"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    let dd = analytics_kit::drawdown::analyze(&prices);
    let expected_max: f64 = fx["data"]["expected_max_drawdown"].as_f64().unwrap();
    assert!((dd.max_drawdown - expected_max).abs() < 1e-12);
    let expected_underwater: Vec<f64> = fx["data"]["expected_underwater"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    assert_eq!(expected_underwater.len(), dd.underwater.len());
    for (e, a) in expected_underwater.iter().zip(&dd.underwater) {
        assert!((e - a.fraction).abs() < 1e-9, "{} vs {}", e, a.fraction);
    }
    let expected_recovery = fx["data"]["expected_recovery_index"].as_u64();
    assert_eq!(dd.recovery_index.map(|i| i as u64), expected_recovery);
}

#[test]
fn hhi_matches_golden_fixtures() {
    let fx = fixture("hhi-basic.json");
    for case in fx["data"]["cases"].as_array().unwrap() {
        let weights: Vec<i64> = case["weights_bp"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap())
            .collect();
        let expected = case["expected_hhi"].as_i64().unwrap();
        assert_eq!(
            analytics_kit::concentration::hhi(&weights).expect("hhi"),
            expected
        );
    }
}

#[test]
fn hhi_rejects_wrong_sum() {
    let err = analytics_kit::concentration::hhi(&[5000, 3000, 1000]);
    assert!(err.is_err());
}

#[test]
fn fixture_envelope_shape() {
    let fx = fixture("drawdown-basic.json");
    assert_eq!(fx["fmt"], json!("estate.data"));
    assert_eq!(fx["kind"], json!("quant.fixture.v1"));
}

#[test]
fn factor_regression_recovers_synthetic_exactly() {
    let fx = fixture("factor-regression-synthetic.json");
    let rows = rows_from(&fx);
    let res = regress(&rows).expect("ols");
    let tol = fx["data"]["tolerance"].as_f64().unwrap();
    let expected = &fx["data"]["expected"];
    for (i, key) in ["alpha", "beta_mkt", "beta_smb", "beta_hml"]
        .iter()
        .enumerate()
    {
        let e = expected.get(*key).and_then(|v| v.as_f64()).unwrap();
        assert!(
            (res.beta[i] - e).abs() < tol,
            "{}: {} vs {}",
            key,
            res.beta[i],
            e
        );
    }
    assert!((res.r2 - 1.0).abs() < 1e-12, "noise-free fit must be exact");
}

#[test]
fn factor_regression_matches_python_reference_on_real_data() {
    let fx = fixture("factor-regression-spy-real.json");
    let rows = rows_from(&fx);
    let res = regress(&rows).expect("ols");
    let tol = fx["data"]["tolerance"].as_f64().unwrap();
    let reference = &fx["data"]["reference"];
    let betas = reference["beta"].as_array().unwrap();
    for (j, e) in betas.iter().enumerate() {
        let e = e.as_f64().unwrap();
        assert!(
            (res.beta[j] - e).abs() < tol,
            "beta[{}]: {} vs {}",
            j,
            res.beta[j],
            e
        );
    }
    let r2_ref = reference["r2"].as_f64().unwrap();
    assert!(
        (res.r2 - r2_ref).abs() < tol,
        "r2: {} vs {}",
        res.r2,
        r2_ref
    );
    assert_eq!(res.n, reference["n"].as_u64().unwrap() as usize);
}

#[test]
fn rolling_matches_golden_fixture_spy_qqq() {
    let fx = fixture("rolling-spy-qqq-60d.json");
    let tol = fx["data"]["tolerance"].as_f64().unwrap();
    let spy: Vec<f64> = fx["data"]["returns_spy"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    let qqq: Vec<f64> = fx["data"]["returns_qqq"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    let window = fx["data"]["window"].as_u64().unwrap() as usize;

    let beta = rolling::rolling_beta(&spy, &qqq, window);
    let expected_beta: Vec<f64> = fx["data"]["expected_beta"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    assert_eq!(beta.len(), expected_beta.len());
    for (e, a) in expected_beta.iter().zip(&beta) {
        assert!((e - a).abs() < tol, "beta {e} vs {a}");
    }

    let te = rolling::rolling_tracking_error(&spy, &qqq, window);
    let expected_te: Vec<f64> = fx["data"]["expected_te_annual"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    assert_eq!(te.len(), expected_te.len());
    for (e, a) in expected_te.iter().zip(&te) {
        assert!((e - a).abs() < tol, "te {e} vs {a}");
    }

    let ir = rolling::rolling_information_ratio(&spy, &qqq, window);
    let expected_ir: Vec<f64> = fx["data"]["expected_ir"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    assert_eq!(ir.len(), expected_ir.len());
    for (e, a) in expected_ir.iter().zip(&ir) {
        assert!((e - a).abs() < tol, "ir {e} vs {a}");
    }
}

#[test]
fn probit_matches_python_normal_dist() {
    // spot-check the Acklam probit against python statistics.NormalDist
    let cases = [
        (0.05, -1.6448536269514722),
        (0.025, -1.959963984540054),
        (0.5, 0.0),
        (0.95, 1.6448536269514722),
        (0.99, 2.3263478740408408),
    ];
    for (p, expected) in cases {
        let a = analytics_kit::probit(p);
        assert!(
            (a - expected).abs() < 1e-7,
            "probit({p}) = {a} vs {expected}"
        );
    }
}

#[test]
fn efficient_frontier_matches_numpy_reference() {
    let fx = fixture("efficient-frontier.json");
    let mu: Vec<f64> = fx["data"]["mu"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    let cov: Vec<Vec<f64>> = fx["data"]["cov"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| {
            row.as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap())
                .collect()
        })
        .collect();
    let targets: Vec<f64> = fx["data"]["targets"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    let expected = fx["data"]["expected_frontier"].as_array().unwrap();

    let frontier_pts = frontier::frontier(&mu, &cov, &targets).expect("frontier");
    assert_eq!(frontier_pts.len(), expected.len());
    for (pt, e) in frontier_pts.iter().zip(expected) {
        let e_var = e["variance"].as_f64().unwrap();
        let e_w = e["weights"].as_array().unwrap();
        // the closed form matches the variance to float precision; the
        // weights match where the frontier is non-degenerate
        assert!(
            (pt.variance - e_var).abs() < 1e-15,
            "var {} vs {}",
            pt.variance,
            e_var
        );
        for (w, ew) in pt.weights.iter().zip(e_w) {
            let ew = ew.as_f64().unwrap();
            assert!((w - ew).abs() < 1e-9, "w {} vs {}", w, ew);
        }
    }

    let tan = frontier::tangency_portfolio(&mu, &cov, fx["data"]["rf_daily"].as_f64().unwrap())
        .expect("tangency");
    let e_tan = &fx["data"]["expected_tangency"];
    for (a, e) in tan.weights.iter().zip(e_tan["weights"].as_array().unwrap()) {
        assert!((a - e.as_f64().unwrap()).abs() < 1e-12);
    }
    assert!((tan.sharpe_annual - e_tan["sharpe_annual"].as_f64().unwrap()).abs() < 1e-12);
}

#[test]
fn style_box_places_terciles() {
    let fx = fixture("style-box.json");
    let loadings: Vec<(f64, f64)> = fx["data"]["loadings"]
        .as_array()
        .unwrap()
        .iter()
        .map(|l| {
            (
                l["smb_beta"].as_f64().unwrap(),
                l["hml_beta"].as_f64().unwrap(),
            )
        })
        .collect();
    let cells = stylebox::style_cells(&loadings).expect("fixture loadings are finite");
    let expected = fx["data"]["expected_cells"].as_array().unwrap();
    for (i, e) in expected.iter().enumerate() {
        assert_eq!(
            cells[i].0,
            e["size"].as_u64().unwrap() as usize,
            "size bucket {i}"
        );
        assert_eq!(
            cells[i].1,
            e["value"].as_u64().unwrap() as usize,
            "value bucket {i}"
        );
    }
}

#[test]
fn overlap_matches_golden_fixture_spy_qqq() {
    let fx = fixture("overlap-spy-qqq.json");
    let to_map = |v: &serde_json::Value| -> std::collections::BTreeMap<String, f64> {
        v.as_object()
            .unwrap()
            .iter()
            .map(|(k, val)| (k.clone(), val.as_f64().unwrap()))
            .collect()
    };
    let a = to_map(&fx["data"]["holdings_a"]);
    let b = to_map(&fx["data"]["holdings_b"]);
    let a_set: std::collections::BTreeSet<String> = a.keys().cloned().collect();
    let b_set: std::collections::BTreeSet<String> = b.keys().cloned().collect();
    assert!(
        (overlap::jaccard(&a_set, &b_set) - fx["data"]["expected_jaccard"].as_f64().unwrap()).abs()
            < 1e-12
    );
    assert!(
        (overlap::weighted_overlap(&a, &b)
            - fx["data"]["expected_weighted_overlap"].as_f64().unwrap())
        .abs()
            < 1e-12
    );
}

/// Case-level conformance for a recorded `input`/`expected` fixture:
/// f64 leaves use the fixture's combined tolerance (NS-20).
fn assert_close(actual: f64, expected: f64, atol: f64, rtol: f64, case: &str) {
    assert!(
        (actual - expected).abs() <= atol + rtol * expected.abs(),
        "{case}: {actual} vs {expected}"
    );
}

#[test]
fn historical_var_matches_golden_fixture() {
    let fx = fixture("tail-historical-var.json");
    let atol = fx["data"]["tolerance"]["atol"].as_f64().unwrap();
    let rtol = fx["data"]["tolerance"]["rtol"].as_f64().unwrap();
    for case in fx["data"]["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let returns: Vec<f64> = case["input"]["returns"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        let confidence = case["input"]["confidence"].as_f64().unwrap();
        let expected = case["expected"].as_f64().unwrap();
        let actual = tail::historical_var(&returns, confidence).expect("fixture series non-empty");
        assert_close(actual, expected, atol, rtol, name);
    }
}

#[test]
fn rolling_heatmap_matches_golden_fixture() {
    let fx = fixture("rolling-heatmap.json");
    let atol = fx["data"]["tolerance"]["atol"].as_f64().unwrap();
    let rtol = fx["data"]["tolerance"]["rtol"].as_f64().unwrap();
    for case in fx["data"]["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let assets: Vec<Vec<f64>> = case["input"]["assets"]
            .as_array()
            .unwrap()
            .iter()
            .map(|row| {
                row.as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_f64().unwrap())
                    .collect()
            })
            .collect();
        let benchmark: Vec<f64> = case["input"]["benchmark"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        let window = case["input"]["window"].as_u64().unwrap() as usize;
        let refs: Vec<&[f64]> = assets.iter().map(Vec::as_slice).collect();
        let actual = rolling::rolling_beta_heatmap(&refs, &benchmark, window);
        let expected = case["expected"]["beta"].as_array().unwrap();
        assert_eq!(actual.len(), expected.len(), "{name}: row count");
        for (row, expected_row) in actual.iter().zip(expected) {
            let expected_row = expected_row.as_array().unwrap();
            assert_eq!(row.len(), expected_row.len(), "{name}: column count");
            for (&a, e) in row.iter().zip(expected_row) {
                assert_close(a, e.as_f64().unwrap(), atol, rtol, name);
            }
        }
    }
}
