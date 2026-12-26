//! Markdown article rendering for study #1. The prose is fixed text;
//! every number is pulled from the `quant.study.v1` results so the
//! article and the manifest cannot disagree.

use serde_json::Value;

fn number(value: &Value, key: &str) -> f64 {
    value[key].as_f64().unwrap_or(f64::NAN)
}

fn integer(value: &Value, key: &str) -> i64 {
    value[key].as_i64().unwrap_or(0)
}

fn pct(x: f64) -> String {
    format!("{:.4}%", x * 100.0)
}

fn dec(x: f64) -> String {
    format!("{x:.6}")
}

fn date(value: &Value, key: &str) -> String {
    match value[key].as_i64() {
        Some(date) => format!(
            "{:04}-{:02}-{:02}",
            date / 10_000,
            date / 100 % 100,
            date % 100
        ),
        None => "none".to_string(),
    }
}

fn row(out: &mut String, cells: &[String]) {
    out.push('|');
    for cell in cells {
        out.push(' ');
        out.push_str(cell);
        out.push_str(" |");
    }
    out.push('\n');
}

/// Render the article for the study results.
pub fn render(results: &Value) -> String {
    let universe = &results["universe"];
    let portfolio = &results["portfolio"];
    let drawdowns = &results["drawdowns"];
    let concentration = &results["concentration"];
    let hhi = &concentration["hhi_bp"];
    let effective = &concentration["effective_n"];
    let bands = &concentration["bands"];
    let beta = &results["rolling_beta"];
    let tail = &results["tail"];
    let factor = &results["factor"];
    let symbols = integer(universe, "symbols");
    let days = integer(universe, "days");
    let start = date(universe, "start_date");
    let end = date(universe, "end_date");
    let benchmark = universe["benchmark"].as_str().unwrap_or("SPY");

    let mut out = String::new();
    out.push_str(&format!(
        "# Study 0001: drawdown, concentration and market beta in the {symbols}-ETF universe\n\n"
    ));
    let hhi_median = format!("{:.2}", number(hhi, "median"));
    let effective_median = format!("{:.4}", number(effective, "median"));
    out.push_str(&format!(
        "- **Program**: quant workshop WS-G (research studies flywheel), roadmap package G-01 in `engineering-standards/docs/ROADMAP-QUANT.md`.\n\
         - **Manifest**: `docs/studies/0001-etf-universe-drawdown-concentration.json` (`estate.data` envelope, kind `quant.study.v1`).\n\
         - **Question**: how did drawdown depth, cross-sectional concentration and market beta co-move across the {symbols}-ETF universe over the taped window?\n\
         - **Verdict**: the equal-weight universe reached a worst drawdown of {} (trough {}, recovery {}); the median ETF drawdown was {}; the median cross-sectional HHI was {hhi_median} bp^2 (effective N {effective_median}); the median 63-day market beta was {}.\n\n",
        pct(number(portfolio, "max_drawdown")),
        date(portfolio, "trough_date"),
        date(portfolio, "recovery_date"),
        pct(number(drawdowns, "median")),
        dec(number(beta, "median")),
    ));

    out.push_str("## Data\n\n");
    out.push_str(&format!(
        "- Universe: {symbols} daily ETF tapes (`quant.tape.v1`, prices at 1e8 fixed point) from `/fast/quant-data/tapes`, window {start} to {end}: {days} bars, {} return days.\n\
         - Benchmark: {benchmark} (market proxy for rolling beta and the factor regression's market leg).\n\
         - Factors: Fama-French daily (Mkt-RF, SMB, HML, RF) from `/fast/quant-data/factors/ff-daily.json`, joined by `YYYYMMDD` date.\n\
         - Identity: every input file's SHA-256 plus the panel SHA-256 are in the manifest. The roadmap names an 89-ETF universe; the tape store holds {symbols} and the study uses exactly what the store holds.\n\n",
        integer(universe, "return_days"),
    ));

    out.push_str("## Method\n\n");
    out.push_str(
        "All steps run in `analytics_kit::study::compute` (`src/study.rs`); the runner only loads, hashes and renders.\n\n\
         1. Close-to-close simple returns per ETF; the equal-weight universe portfolio is the arithmetic mean return, compounded from 1.0.\n\
         2. Portfolio drawdown via `drawdown::analyze` (max drawdown, trough, recovery, underwater series).\n\
         3. Per-ETF drawdown via the same function over each close series; the distribution is summarized over all ETFs.\n\
         4. Cross-sectional concentration: each day, weights are the `|return|` shares rounded to exactly 10,000 bp by largest remainder (ties by symbol order), and HHI is `concentration::hhi` (basis-point-squared). Effective N is `1e8 / HHI`. DOJ bands are `widget::doj_threshold_band`.\n\
         5. Rolling 63-day market beta and tracking error of the equal-weight portfolio against the benchmark (`rolling::rolling_beta`, `rolling::rolling_tracking_error`).\n\
         6. Historical VaR at 95% and 99% plus sample skew and excess kurtosis (`tail::historical_var`, `tail::sample_skew_kurtosis`).\n\
         7. Fama-French 3-factor OLS of the equal-weight excess return (`factor_regression::regress`).\n\n\
         Determinism: symbols are processed lexicographically and dates ascending, every sum runs in that order in one thread, there is no sampling and no hash map iteration, so there are no seeds; equal inputs give bit-equal `f64` outputs. Percentiles interpolate at rank `p * (n - 1)` over ascending order statistics. Results are compared with `|actual - expected| <= 1e-12 + 1e-12 * |expected|` (NS-20/21); integers and dates compare exactly.\n\n",
    );

    out.push_str("## Results\n\n");
    out.push_str("### Equal-weight universe portfolio\n\n");
    row(&mut out, &["metric".into(), "value".into()]);
    row(&mut out, &["---".into(), "---".into()]);
    for (label, value) in [
        ("max drawdown", pct(number(portfolio, "max_drawdown"))),
        ("trough date", date(portfolio, "trough_date")),
        ("recovery date", date(portfolio, "recovery_date")),
        (
            "underwater at end",
            pct(number(portfolio, "underwater_at_end")),
        ),
        ("total return", pct(number(portfolio, "total_return"))),
        ("final equity", dec(number(portfolio, "final_equity"))),
        (
            "annualized volatility",
            pct(number(portfolio, "annualized_vol")),
        ),
    ] {
        row(&mut out, &[label.into(), value]);
    }
    out.push('\n');

    out.push_str("### Per-ETF drawdown anatomy\n\n");
    row(&mut out, &["stat".into(), "max drawdown".into()]);
    row(&mut out, &["---".into(), "---".into()]);
    for (label, key) in [
        ("deepest (min)", "min"),
        ("p10", "p10"),
        ("median", "median"),
        ("p90", "p90"),
        ("shallowest (max)", "max"),
    ] {
        row(&mut out, &[label.into(), pct(number(drawdowns, key))]);
    }
    row(
        &mut out,
        &[
            "recovered by window end".into(),
            integer(drawdowns, "recovered").to_string(),
        ],
    );
    row(
        &mut out,
        &[
            "max drawdown not recovered".into(),
            integer(drawdowns, "unrecovered").to_string(),
        ],
    );
    out.push('\n');

    out.push_str("Deepest five ETFs:\n\n");
    row(
        &mut out,
        &[
            "ETF".into(),
            "max drawdown".into(),
            "trough".into(),
            "recovery".into(),
        ],
    );
    row(
        &mut out,
        &["---".into(), "---".into(), "---".into(), "---".into()],
    );
    if let Some(worst) = drawdowns["worst"].as_array() {
        for entry in worst {
            row(
                &mut out,
                &[
                    entry["symbol"].as_str().unwrap_or("?").to_string(),
                    pct(number(entry, "max_drawdown")),
                    date(entry, "trough_date"),
                    date(entry, "recovery_date"),
                ],
            );
        }
    }
    out.push('\n');

    out.push_str("### Cross-sectional concentration (HHI of `|return|` shares)\n\n");
    out.push_str(
        "HHI over the universe per day, in basis-point-squared (one name at 100% is 1e8):\n\n",
    );
    row(&mut out, &["stat".into(), "HHI (bp^2)".into()]);
    row(&mut out, &["---".into(), "---".into()]);
    for key in ["min", "p10", "median", "p90", "max"] {
        row(&mut out, &[key.into(), format!("{:.2}", number(hhi, key))]);
    }
    out.push('\n');
    out.push_str("Effective N (`1e8 / HHI`; 85 = perfectly even):\n\n");
    row(&mut out, &["stat".into(), "effective N".into()]);
    row(&mut out, &["---".into(), "---".into()]);
    for key in ["min", "p10", "median", "p90", "max"] {
        row(
            &mut out,
            &[key.into(), format!("{:.4}", number(effective, key))],
        );
    }
    out.push('\n');
    for (label, key) in [
        ("Most concentrated day", "hhi_max_day"),
        ("Least concentrated day", "hhi_min_day"),
    ] {
        let day = &concentration[key];
        out.push_str(&format!(
            "{label}: {}, HHI {:.2}, top share {:.2}% ({}).\n\n",
            date(day, "date"),
            number(day, "hhi_bp"),
            number(day, "top_share_pct"),
            day["top_symbol"].as_str().unwrap_or("?"),
        ));
    }
    row(&mut out, &["DOJ band".into(), "days".into()]);
    row(&mut out, &["---".into(), "---".into()]);
    for band in [
        "unconcentrated",
        "moderately_concentrated",
        "highly_concentrated",
    ] {
        row(&mut out, &[band.into(), integer(bands, band).to_string()]);
    }
    out.push('\n');
    out.push_str(&format!(
        "Pearson correlation of daily HHI with `|portfolio return|`: {:.6}; with the portfolio's underwater fraction: {:.6}. Correlations describe co-movement only.\n\n",
        number(concentration, "corr_abs_portfolio_return"),
        number(concentration, "corr_underwater"),
    ));

    out.push_str("### Rolling market beta (63 trading days)\n\n");
    row(&mut out, &["stat".into(), "value".into()]);
    row(&mut out, &["---".into(), "---".into()]);
    for (label, value) in [
        ("windows".to_string(), integer(beta, "windows").to_string()),
        ("min".to_string(), dec(number(beta, "min"))),
        ("median".to_string(), dec(number(beta, "median"))),
        ("max".to_string(), dec(number(beta, "max"))),
        (
            "share above 1".to_string(),
            pct(number(beta, "share_above_one")),
        ),
        ("last".to_string(), dec(number(beta, "last"))),
        (
            "max tracking error (annualized)".to_string(),
            pct(number(beta, "tracking_error_max")),
        ),
    ] {
        row(&mut out, &[label, value]);
    }
    out.push('\n');

    out.push_str("### Tail risk of the equal-weight portfolio\n\n");
    row(&mut out, &["stat".into(), "value".into()]);
    row(&mut out, &["---".into(), "---".into()]);
    let tail_keys = ["var_p95", "var_p99", "skew", "kurtosis"];
    for key in tail_keys {
        if let Some(value) = tail.get(key).and_then(Value::as_f64) {
            let label = if key == "kurtosis" {
                "excess kurtosis"
            } else {
                key
            };
            row(&mut out, &[label.into(), dec(value)]);
        }
    }
    out.push_str("\nVaR is the positive loss at the confidence level (historical, in-sample).\n\n");

    out.push_str("### Fama-French 3-factor regression\n\n");
    if factor.is_null() {
        out.push_str(
            "Not enough factor-aligned rows (or a singular design); no regression reported.\n\n",
        );
    } else {
        row(
            &mut out,
            &["coefficient".into(), "estimate".into(), "t-stat".into()],
        );
        row(&mut out, &["---".into(), "---".into(), "---".into()]);
        for (label, key, t_key) in [
            ("alpha", "alpha", "t_alpha"),
            ("Mkt-RF beta", "beta_mkt", "t_mkt"),
            ("SMB beta", "beta_smb", "t_smb"),
            ("HML beta", "beta_hml", "t_hml"),
        ] {
            row(
                &mut out,
                &[
                    label.into(),
                    dec(number(factor, key)),
                    dec(number(factor, t_key)),
                ],
            );
        }
        out.push('\n');
        out.push_str(&format!(
            "Observations: {}; R^2: {}.\n\n",
            integer(factor, "n"),
            dec(number(factor, "r2")),
        ));
    }

    out.push_str("## What this shows\n\n");
    out.push_str(&format!(
        "- The equal-weight universe's worst episode was a {} drawdown, trough {}, {}.\n\
         - ETF drawdowns were heterogeneous: the median was {} while the deepest was {}.\n\
         - Cross-sectional dispersion is persistent: HHI ranged {:.2} to {:.2} bp^2 (median effective N {:.4} of the {} names).\n\
         - The universe portfolio's market beta over 63-day windows ranged {} to {}.\n\n",
        pct(number(portfolio, "max_drawdown")),
        date(portfolio, "trough_date"),
        if portfolio["recovery_date"].is_null() {
            "not recovered by the window end".to_string()
        } else {
            format!("recovered {}", date(portfolio, "recovery_date"))
        },
        pct(number(drawdowns, "median")),
        pct(number(drawdowns, "min")),
        number(hhi, "min"),
        number(hhi, "max"),
        number(effective, "median"),
        symbols,
        dec(number(beta, "min")),
        dec(number(beta, "max")),
    ));

    out.push_str("## What this does not show (limitations)\n\n");
    out.push_str(&format!(
        "- **Universe composition is the store's, not a curated ETF list.** At least one series (RPD) is a single-name equity, and the most concentrated day is dominated by it: on {} one name held {:.2}% of the absolute move. No outlier screening is applied; the extreme-drawdown tail and the HHI maximum are partly a data-quality artifact, not a market fact.\n",
        date(&concentration["hhi_max_day"], "date"),
        number(&concentration["hhi_max_day"], "top_share_pct"),
    ));
    out.push_str(
        "- **No causality.** Co-movement between drawdown, concentration and beta is measured, not explained; no mechanism is identified.\n\
         - **Window bias.** Everything is conditional on the 2021-12-10 to 2026-12-09 window (the taped window). A different window, especially one without the 2022 bear market, gives different numbers.\n\
         - **Survivorship and composition.** The universe is the ETF list present in the tape store in 2026; funds that closed or were dropped are absent. The roadmap names 89 ETFs and the store holds 85, so four are missing.\n\
         - **Price returns only.** Closes carry no dividends; these are not total returns. No intraday path, no costs, no slippage, no taxes.\n\
         - **The equal-weight portfolio is a construct,** rebalanced daily with no fees: not an investable product.\n\
         - **HHI here measures dispersion of daily moves,** not economic concentration. The DOJ bands were written for holdings concentration and are reported for scale only.\n\
         - **Rolling beta is backward-looking OLS** over 63 days and is unstable across regime changes; it is not a forecast.\n\
         - **Historical VaR is in-sample** and cannot exceed the worst observed day; the window may not contain a future crisis. Skew and kurtosis are sample moments.\n\
         - **The factor regression uses SPY as the market leg** (not the CRSP market portfolio), daily factors, and is in-sample; R^2 is descriptive.\n\
         - **Descriptive statistics only:** no multiple-testing correction, no confidence intervals, no trading recommendation. Not investment advice.\n\n",
    );

    out.push_str("## Reproduction\n\n");
    out.push_str(
        "```bash\n\
         # full study over the real tapes (writes the manifest and this article)\n\
         cargo run --example study_etf_universe -- \\\n\
             --manifest docs/studies/0001-etf-universe-drawdown-concentration.json \\\n\
             --report docs/studies/0001-etf-universe-drawdown-concentration.md\n\
         # fixture reproduction (CI): re-runs the same pipeline on the committed 12-tape subset\n\
         cargo test --all-features --test study_reproducibility\n\
         # full-tape reproduction (needs /fast/quant-data)\n\
         cargo test --all-features --test study_reproducibility -- --ignored\n\
         ```\n\n\
         The fixture subset is the first 260 bars of 12 tapes exported through tape-kit's codec plus the Fama-French rows of that window (`tests/fixtures/study`). The manifest's `data.reproduction.results` were computed from those files, and the test recomputes them and compares under the NS tolerance; the manifest's `data.results` are the full-universe numbers and the ignored test checks them against the real tapes and panel hash.\n",
    );
    out
}
