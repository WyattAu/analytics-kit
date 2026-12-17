#!/usr/bin/env python3
"""Independent reference for the stress-replay fixture (A-08, N-02).

Pure Python, standard library only. The replay math is re-implemented
here directly from the documented policy (contribution_i = w_i * s_i,
portfolio shock = sum of contributions), and the scenario tables are a
second copy of the documented magnitudes, so the fixture is a
differential test against the Rust implementation (NUMERIC-STANDARD
NS-27).

Scenario provenance (see the module docs of src/stress.rs):

- gfc-2008 / covid-2020 per-asset shocks are APPROXIMATE peak-to-trough
  total returns, rounded from commonly published index drawdowns. They
  are not exact historical series.
- rates-2022 per-asset shocks are close-to-close price returns derived
  from /fast/quant-data tapes (2022-01-03..2022-10-12, SPY's 2022 max
  drawdown), rounded to 1e-8. `--check-tapes` recomputes them from the
  tapes and verifies the embedded table.
- factor scenarios use cumulative Fama-French daily factors from
  /fast/quant-data/factors/ff-daily.json, compounded over each window
  and rounded to 1e-6.

Usage:
    python3 examples/stress_reference.py            # print the envelope
    python3 examples/stress_reference.py --write    # write the fixture
    python3 examples/stress_reference.py --check-tapes  # verify 2022 table
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIXTURE = ROOT / "tests" / "fixtures" / "stress.json"

TAPES_ROOT = Path("/fast/quant-data")

HISTORICAL_ASSETS = ["SPY", "QQQ", "AGG", "TLT", "GLD", "EFA", "HYG"]
FACTOR_ASSETS = ["Mkt-RF", "SMB", "HML"]

GFC_WINDOW = "2007-10-09..2009-03-09"
COVID_WINDOW = "2020-02-19..2020-03-23"
RATES_WINDOW = "2022-01-03..2022-10-12"

SCENARIOS = [
    {
        "name": "gfc-2008",
        "window": GFC_WINDOW,
        "basis": "asset",
        "provenance": "approximate",
        "assets": HISTORICAL_ASSETS,
        "shocks": [-0.55, -0.54, 0.04, 0.25, 0.20, -0.60, -0.30],
    },
    {
        "name": "gfc-2008-factor",
        "window": GFC_WINDOW,
        "basis": "factor",
        "provenance": "tape",
        "assets": FACTOR_ASSETS,
        "shocks": [-0.554191, -0.041178, -0.224758],
    },
    {
        "name": "covid-2020",
        "window": COVID_WINDOW,
        "basis": "asset",
        "provenance": "approximate",
        "assets": HISTORICAL_ASSETS,
        "shocks": [-0.34, -0.28, -0.04, 0.15, -0.03, -0.32, -0.18],
    },
    {
        "name": "covid-2020-factor",
        "window": COVID_WINDOW,
        "basis": "factor",
        "provenance": "tape",
        "assets": FACTOR_ASSETS,
        "shocks": [-0.339560, -0.025540, -0.179239],
    },
    {
        "name": "rates-2022",
        "window": RATES_WINDOW,
        "basis": "asset",
        "provenance": "tape",
        "assets": HISTORICAL_ASSETS,
        "shocks": [
            -0.25360574,
            -0.34609637,
            -0.15728155,
            -0.30457383,
            -0.07330836,
            -0.29650212,
            -0.17695756,
        ],
    },
    {
        "name": "rates-2022-factor",
        "window": RATES_WINDOW,
        "basis": "factor",
        "provenance": "tape",
        "assets": FACTOR_ASSETS,
        "shocks": [-0.252666, -0.022246, 0.217973],
    },
]

# (case name, scenario, weights aligned with the scenario's assets)
WEIGHT_CASES = [
    ("balanced", "gfc-2008", [0.40, 0.15, 0.20, 0.05, 0.05, 0.10, 0.05]),
    ("all-equity", "gfc-2008", [0.50, 0.20, 0.0, 0.0, 0.0, 0.30, 0.0]),
    ("bonds-only", "covid-2020", [0.0, 0.0, 0.70, 0.30, 0.0, 0.0, 0.0]),
    ("all-zero", "covid-2020", [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
    ("single-spy", "rates-2022", [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
    ("balanced", "rates-2022", [0.40, 0.15, 0.20, 0.05, 0.05, 0.10, 0.05]),
    ("equity-long-only", "gfc-2008-factor", [1.0, 0.20, -0.10]),
    ("value-tilt", "rates-2022-factor", [0.95, 0.10, 0.50]),
    ("short-market", "covid-2020-factor", [-0.50, 0.0, 0.0]),
]

# (case name, scenario, holdings as [name, weight]; order is arbitrary
# and repeated names aggregate)
NAMED_CASES = [
    (
        "named-permuted-duplicate",
        "rates-2022",
        [
            ["AGG", 0.25],
            ["HYG", 0.05],
            ["SPY", 0.20],
            ["TLT", 0.05],
            ["SPY", 0.20],
            ["GLD", 0.05],
            ["EFA", 0.10],
            ["QQQ", 0.10],
        ],
    ),
    (
        "named-sparse",
        "gfc-2008",
        [["TLT", 0.5], ["SPY", 0.25], ["GLD", 0.25]],
    ),
    (
        "named-factor",
        "covid-2020-factor",
        [["HML", -0.1], ["Mkt-RF", 1.0], ["SMB", 0.2]],
    ),
]


def drawdown_class(shock):
    loss = -shock
    if loss <= 0.0:
        return "no-loss"
    if loss < 0.05:
        return "mild"
    if loss < 0.15:
        return "moderate"
    if loss < 0.30:
        return "severe"
    return "extreme"


def replay(weights, shocks):
    if len(weights) != len(shocks):
        raise ValueError("weights and shocks must be equal length")
    contributions = [w * s for w, s in zip(weights, shocks)]
    shock = sum(contributions)
    worst = None
    if contributions:
        worst = 0
        for i, c in enumerate(contributions):
            if c < contributions[worst]:
                worst = i
    return {
        "portfolio_shock": shock,
        "per_asset_contribution": contributions,
        "worst_asset": worst,
        "drawdown_class": drawdown_class(shock),
    }


def by_name(name):
    for scenario in SCENARIOS:
        if scenario["name"] == name:
            return scenario
    raise KeyError(name)


def build_cases():
    cases = []
    for case_name, scenario_name, weights in WEIGHT_CASES:
        scenario = by_name(scenario_name)
        cases.append(
            {
                "name": f"{case_name}@{scenario_name}",
                "input": {"scenario": scenario_name, "weights": weights},
                "expected": replay(weights, scenario["shocks"]),
            }
        )
    for case_name, scenario_name, holdings in NAMED_CASES:
        scenario = by_name(scenario_name)
        weights = [0.0] * len(scenario["assets"])
        for name, weight in holdings:
            weights[scenario["assets"].index(name)] += weight
        cases.append(
            {
                "name": f"{case_name}@{scenario_name}",
                "input": {"scenario": scenario_name, "holdings": holdings},
                "expected": replay(weights, scenario["shocks"]),
            }
        )
    return cases


def build_envelope():
    return {
        "fmt": "estate.data",
        "ver": 1,
        "kind": "quant.fixture.v1",
        "updated_at": "2026-12-15T00:00:00Z",
        "data": {
            "name": "stress-historical-replay",
            "reference": {"implementation": "python", "version": "1"},
            "tolerance": {"atol": 1e-09, "rtol": 1e-12},
            "scenarios": SCENARIOS,
            "cases": build_cases(),
        },
    }


def tape_closes(symbol):
    import datetime

    path = TAPES_ROOT / "tapes" / f"{symbol}-1d.json"
    candles = json.loads(path.read_text())["data"]["candles"]
    return {
        datetime.datetime.fromtimestamp(
            c["ts"] / 1000, datetime.timezone.utc
        ).date(): c["c"]
        / 1e8
        for c in candles
    }


def check_tapes():
    """Recompute the 2022 table from the tapes and compare."""
    import datetime

    start = datetime.date(2022, 1, 3)
    end = datetime.date(2022, 10, 12)
    expected = by_name("rates-2022")
    for symbol, pinned in zip(expected["assets"], expected["shocks"]):
        closes = tape_closes(symbol)
        actual = closes[end] / closes[start] - 1
        if abs(actual - pinned) > 5e-09:
            raise SystemExit(
                f"{symbol}: embedded {pinned!r} != tape {actual!r} (rounded 1e-8)"
            )
    print("rates-2022 table matches the tapes (2022-01-03..2022-10-12)")


def main(argv):
    if "--check-tapes" in argv:
        check_tapes()
        return 0
    envelope = build_envelope()
    text = json.dumps(envelope, indent=1, sort_keys=False) + "\n"
    if "--write" in argv:
        FIXTURE.write_text(text)
        print(f"wrote {FIXTURE}")
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
