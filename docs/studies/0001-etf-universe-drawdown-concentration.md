# Study 0001: drawdown, concentration and market beta in the 85-ETF universe

- **Program**: quant workshop WS-G (research studies flywheel), roadmap package G-01 in `engineering-standards/docs/ROADMAP-QUANT.md`.
- **Manifest**: `docs/studies/0001-etf-universe-drawdown-concentration.json` (`estate.data` envelope, kind `quant.study.v1`).
- **Question**: how did drawdown depth, cross-sectional concentration and market beta co-move across the 85-ETF universe over the taped window?
- **Verdict**: the equal-weight universe reached a worst drawdown of -23.4911% (trough 2022-10-14, recovery 2024-02-23); the median ETF drawdown was -28.7678%; the median cross-sectional HHI was 2134134.00 bp^2 (effective N 46.8574); the median 63-day market beta was 0.776733.

## Data

- Universe: 85 daily ETF tapes (`quant.tape.v1`, prices at 1e8 fixed point) from `/fast/quant-data/tapes`, window 2021-12-10 to 2026-12-09: 1254 bars, 1253 return days.
- Benchmark: SPY (market proxy for rolling beta and the factor regression's market leg).
- Factors: Fama-French daily (Mkt-RF, SMB, HML, RF) from `/fast/quant-data/factors/ff-daily.json`, joined by `YYYYMMDD` date.
- Identity: every input file's SHA-256 plus the panel SHA-256 are in the manifest. The roadmap names an 89-ETF universe; the tape store holds 85 and the study uses exactly what the store holds.

## Method

All steps run in `analytics_kit::study::compute` (`src/study.rs`); the runner only loads, hashes and renders.

1. Close-to-close simple returns per ETF; the equal-weight universe portfolio is the arithmetic mean return, compounded from 1.0.
2. Portfolio drawdown via `drawdown::analyze` (max drawdown, trough, recovery, underwater series).
3. Per-ETF drawdown via the same function over each close series; the distribution is summarized over all ETFs.
4. Cross-sectional concentration: each day, weights are the `|return|` shares rounded to exactly 10,000 bp by largest remainder (ties by symbol order), and HHI is `concentration::hhi` (basis-point-squared). Effective N is `1e8 / HHI`. DOJ bands are `widget::doj_threshold_band`.
5. Rolling 63-day market beta and tracking error of the equal-weight portfolio against the benchmark (`rolling::rolling_beta`, `rolling::rolling_tracking_error`).
6. Historical VaR at 95% and 99% plus sample skew and excess kurtosis (`tail::historical_var`, `tail::sample_skew_kurtosis`).
7. Fama-French 3-factor OLS of the equal-weight excess return (`factor_regression::regress`).

Determinism: symbols are processed lexicographically and dates ascending, every sum runs in that order in one thread, there is no sampling and no hash map iteration, so there are no seeds; equal inputs give bit-equal `f64` outputs. Percentiles interpolate at rank `p * (n - 1)` over ascending order statistics. Results are compared with `|actual - expected| <= 1e-12 + 1e-12 * |expected|` (NS-20/21); integers and dates compare exactly.

## Results

### Equal-weight universe portfolio

| metric | value |
| --- | --- |
| max drawdown | -23.4911% |
| trough date | 2022-10-14 |
| recovery date | 2024-02-23 |
| underwater at end | -5.8866% |
| total return | 39.6167% |
| final equity | 1.396167 |
| annualized volatility | 14.3390% |

### Per-ETF drawdown anatomy

| stat | max drawdown |
| --- | --- |
| deepest (min) | -95.8562% |
| p10 | -43.5892% |
| median | -28.7678% |
| p90 | -18.5506% |
| shallowest (max) | -6.1559% |
| recovered by window end | 63 |
| max drawdown not recovered | 22 |

Deepest five ETFs:

| ETF | max drawdown | trough | recovery |
| --- | --- | --- | --- |
| RPD | -95.8562% | 2026-04-09 | none |
| ARKK | -70.0818% | 2022-12-28 | none |
| SLV | -65.1136% | 2026-11-24 | none |
| EPOL | -53.6132% | 2022-10-12 | 2023-12-14 |
| TLT | -48.9541% | 2026-10-05 | none |

### Cross-sectional concentration (HHI of `|return|` shares)

HHI over the universe per day, in basis-point-squared (one name at 100% is 1e8):

| stat | HHI (bp^2) |
| --- | --- |
| min | 1320810.00 |
| p10 | 1612105.20 |
| median | 2134134.00 |
| p90 | 3077492.40 |
| max | 18262398.00 |

Effective N (`1e8 / HHI`; 85 = perfectly even):

| stat | effective N |
| --- | --- |
| min | 5.4757 |
| p10 | 32.4940 |
| median | 46.8574 |
| p90 | 62.0307 |
| max | 75.7111 |

Most concentrated day: 2024-05-08, HHI 18262398.00, top share 41.53% (RPD).

Least concentrated day: 2022-06-13, HHI 1320810.00, top share 2.89% (ARKK).

| DOJ band | days |
| --- | --- |
| unconcentrated | 1252 |
| moderately_concentrated | 1 |
| highly_concentrated | 0 |

Pearson correlation of daily HHI with `|portfolio return|`: -0.338321; with the portfolio's underwater fraction: 0.163874. Correlations describe co-movement only.

### Rolling market beta (63 trading days)

| stat | value |
| --- | --- |
| windows | 1191 |
| min | 0.613042 |
| median | 0.776733 |
| max | 1.032006 |
| share above 1 | 1.3434% |
| last | 0.775607 |
| max tracking error (annualized) | 12.0850% |

### Tail risk of the equal-weight portfolio

| stat | value |
| --- | --- |
| var_p95 | 0.013987 |
| var_p99 | 0.025405 |
| skew | 0.146764 |
| excess kurtosis | 5.322043 |

VaR is the positive loss at the confidence level (historical, in-sample).

### Fama-French 3-factor regression

| coefficient | estimate | t-stat |
| --- | --- | --- |
| alpha | -0.000037 | -0.013526 |
| Mkt-RF beta | 0.766387 | 252.336901 |
| SMB beta | 0.175824 | 64.028759 |
| HML beta | 0.087731 | 31.987740 |

Observations: 1226; R^2: 0.905282.

## What this shows

- The equal-weight universe's worst episode was a -23.4911% drawdown, trough 2022-10-14, recovered 2024-02-23.
- ETF drawdowns were heterogeneous: the median was -28.7678% while the deepest was -95.8562%.
- Cross-sectional dispersion is persistent: HHI ranged 1320810.00 to 18262398.00 bp^2 (median effective N 46.8574 of the 85 names).
- The universe portfolio's market beta over 63-day windows ranged 0.613042 to 1.032006.

## What this does not show (limitations)

- **Universe composition is the store's, not a curated ETF list.** At least one series (RPD) is a single-name equity, and the most concentrated day is dominated by it: on 2024-05-08 one name held 41.53% of the absolute move. No outlier screening is applied; the extreme-drawdown tail and the HHI maximum are partly a data-quality artifact, not a market fact.
- **No causality.** Co-movement between drawdown, concentration and beta is measured, not explained; no mechanism is identified.
- **Window bias.** Everything is conditional on the 2021-12-10 to 2026-12-09 window (the taped window). A different window, especially one without the 2022 bear market, gives different numbers.
- **Survivorship and composition.** The universe is the ETF list present in the tape store in 2026; funds that closed or were dropped are absent. The roadmap names 89 ETFs and the store holds 85, so four are missing.
- **Price returns only.** Closes carry no dividends; these are not total returns. No intraday path, no costs, no slippage, no taxes.
- **The equal-weight portfolio is a construct,** rebalanced daily with no fees: not an investable product.
- **HHI here measures dispersion of daily moves,** not economic concentration. The DOJ bands were written for holdings concentration and are reported for scale only.
- **Rolling beta is backward-looking OLS** over 63 days and is unstable across regime changes; it is not a forecast.
- **Historical VaR is in-sample** and cannot exceed the worst observed day; the window may not contain a future crisis. Skew and kurtosis are sample moments.
- **The factor regression uses SPY as the market leg** (not the CRSP market portfolio), daily factors, and is in-sample; R^2 is descriptive.
- **Descriptive statistics only:** no multiple-testing correction, no confidence intervals, no trading recommendation. Not investment advice.

## Reproduction

```bash
# full study over the real tapes (writes the manifest and this article)
cargo run --example study_etf_universe -- \
--manifest docs/studies/0001-etf-universe-drawdown-concentration.json \
--report docs/studies/0001-etf-universe-drawdown-concentration.md
# fixture reproduction (CI): re-runs the same pipeline on the committed 12-tape subset
cargo test --all-features --test study_reproducibility
# full-tape reproduction (needs /fast/quant-data)
cargo test --all-features --test study_reproducibility -- --ignored
```

The fixture subset is the first 260 bars of 12 tapes exported through tape-kit's codec plus the Fama-French rows of that window (`tests/fixtures/study`). The manifest's `data.reproduction.results` were computed from those files, and the test recomputes them and compares under the NS tolerance; the manifest's `data.results` are the full-universe numbers and the ignored test checks them against the real tapes and panel hash.
