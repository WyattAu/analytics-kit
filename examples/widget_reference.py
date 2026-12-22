#!/usr/bin/env python3
"""Independent references for the widget fixtures (WS-D).

Pure Python, standard library only, sharing no code with the Rust
implementation (NUMERIC-STANDARD NS-27). The HHI reference normalises
relative weights to basis points with integer arithmetic and the DOJ
overlay; the rolling reference computes population moments directly;
the tail-VaR reference reuses the independent Cornish-Fisher moments,
quantile, and Simpson ES integral; the omega and stylebox references
re-implement their documented rules.

Usage:
    python3 examples/widget_reference.py            # print the envelopes
    python3 examples/widget_reference.py --write    # write the fixtures
"""

import json
import math
import sys
from pathlib import Path

from attribution_reference import brinson
from cf_var_reference import expected as cf_var_expected
from frontier_reference import (
    RF_DAILY,
    SPY_QQQ_AGG_COV,
    SPY_QQQ_AGG_MU,
    dot,
    frontier_points,
    tangency,
)
from momentum_reference import momentum_signal, relative_strength, rotation_rank
from stress_reference import SCENARIOS as STRESS_SCENARIOS
from stress_reference import replay as stress_replay

FIXTURES = Path(__file__).resolve().parent.parent / "tests" / "fixtures"

TRADING_DAYS = 252.0


def normalize_bp(weights):
    """Relative integer weights -> exactly 10,000 bp (floor share + drift)."""
    total = sum(weights)
    if total == 0:
        return None
    bp = [w * 10_000 // total for w in weights]
    bp[0] += 10_000 - sum(bp)
    return bp


def hhi(bp):
    assert sum(bp) == 10_000
    return sum(w * w for w in bp)


def doj_band(h):
    if h > 25_000_000:
        return "highly_concentrated"
    if h >= 15_000_000:
        return "moderately_concentrated"
    return "unconcentrated"


def hhi_widget(case):
    weights = case["weights"]
    sectors = case.get("sectors")
    bp = normalize_bp(weights)
    if bp is None:
        h, sector_h = 0, (0 if sectors is not None else None)
    else:
        h = hhi(bp)
        sector_h = None
        if sectors is not None:
            assert len(sectors) == len(weights)
            totals = {}
            for label, w in zip(sectors, bp):
                totals[label] = totals.get(label, 0) + w
            sector_h = hhi(list(totals.values()))
    expected = {"hhi": h, "doj_threshold_band": doj_band(h)}
    if sector_h is not None:
        expected["sector_hhi"] = sector_h
    return expected


def mean(v):
    return sum(v) / len(v)


def rolling_widget(case):
    asset, benchmark, window = case["asset"], case["benchmark"], case["window"]
    n = min(len(asset), len(benchmark))
    count = n - window + 1 if window >= 2 and window <= n else 0
    beta, te, ir = [], [], []
    for i in range(count):
        a, b = asset[i : i + window], benchmark[i : i + window]
        ma, mb = mean(a), mean(b)
        cov = sum((x - ma) * (y - mb) for x, y in zip(a, b))
        var = sum((y - mb) ** 2 for y in b)
        beta.append(cov / var if var > 0 else 0.0)
        active = [x - y for x, y in zip(a, b)]
        m = mean(active)
        sd = math.sqrt(sum((d - m) ** 2 for d in active) / len(active))
        te.append(sd * math.sqrt(TRADING_DAYS))
        if sd > 0:
            ir.append(m * math.sqrt(TRADING_DAYS) / sd)
        elif sd == 0:
            ir.append(0.0)
        else:
            ir.append(float("nan"))
    return {"beta": beta, "tracking_error": te, "information_ratio": ir}


def tail_var_widget(case):
    """Cornish-Fisher VaR/ES: the independent reference in cf_var_reference."""
    return cf_var_expected(case["returns"], case["confidence"])


OMEGA_SATURATED = sys.float_info.max


def omega(returns, threshold):
    """Omega ratio with the documented zero-denominator policy."""
    if not returns:
        return float("nan")
    gains = 0.0
    losses = 0.0
    for r in returns:
        excess = r - threshold
        if excess > 0.0:
            gains += excess
        else:
            losses -= excess
    if losses == 0.0:
        return 1.0 if gains == 0.0 else OMEGA_SATURATED
    ratio = gains / losses
    return OMEGA_SATURATED if ratio > OMEGA_SATURATED else ratio


def omega_widget(case):
    return {
        "surface": [
            [threshold, omega(case["returns"], threshold)]
            for threshold in case["thresholds"]
        ]
    }


STYLEBOX_THRESHOLD = 0.25

CELL_NAMES = [
    ["value-small", "blend-small", "growth-small"],
    ["value-mid", "blend-mid", "growth-mid"],
    ["value-large", "blend-large", "growth-large"],
]


def stylebox_widget(case):
    """Threshold classifier over {market, size, value} loadings."""
    loadings = case["loadings"]
    if loadings["size"] >= STYLEBOX_THRESHOLD:
        size, size_index = "small", 0
    elif loadings["size"] <= -STYLEBOX_THRESHOLD:
        size, size_index = "large", 2
    else:
        size, size_index = "mid", 1
    if loadings["value"] >= STYLEBOX_THRESHOLD:
        style, style_index = "value", 0
    elif loadings["value"] <= -STYLEBOX_THRESHOLD:
        style, style_index = "growth", 2
    else:
        style, style_index = "blend", 1
    return {
        "size": size,
        "style": style,
        "cell": [size_index, style_index],
        "name": CELL_NAMES[size_index][style_index],
    }


HHI_CASES = [
    {"name": "concentrated", "weights": [6000, 3000, 1000]},
    {"name": "equal-ten", "weights": [1000] * 10},
    {"name": "moderate", "weights": [3000, 2000, 2000, 1000, 1000, 1000]},
    {"name": "boundary-moderate", "weights": [1, 1, 1, 1]},
    {"name": "normalized", "weights": [1, 2, 3]},
    {"name": "monopoly", "weights": [100, 0, 0]},
    {
        "name": "sectors",
        "weights": [5000, 3000, 2000],
        "sectors": ["tech", "tech", "energy"],
    },
    {"name": "all-zero", "weights": [0, 0, 0]},
    {"name": "empty", "weights": []},
]

ROLLING_CASES = [
    {
        "name": "window-4",
        "asset": [0.01, -0.005, 0.02, 0.0, -0.01, 0.015, 0.005, -0.02, 0.01, 0.0, 0.025, -0.005],
        "benchmark": [0.008, -0.003, 0.015, 0.002, -0.008, 0.01, 0.004, -0.015, 0.008, 0.001, 0.018, -0.004],
        "window": 4,
    },
    {
        "name": "window-longer-than-series",
        "asset": [0.01, -0.005, 0.02, 0.0, -0.01, 0.015],
        "benchmark": [0.008, -0.003, 0.015, 0.002, -0.008, 0.01],
        "window": 20,
    },
    {
        "name": "window-1",
        "asset": [0.01, -0.005, 0.02],
        "benchmark": [0.008, -0.003, 0.015],
        "window": 1,
    },
    {
        "name": "unequal-lengths",
        "asset": [0.01, -0.005, 0.02, 0.0, -0.01, 0.015],
        "benchmark": [0.008, -0.003, 0.015, 0.002],
        "window": 3,
    },
    {
        "name": "constant-benchmark",
        "asset": [0.01, -0.005, 0.02, 0.0, -0.01],
        "benchmark": [0.001, 0.001, 0.001, 0.001, 0.001],
        "window": 3,
    },
    {
        "name": "identical-series",
        "asset": [0.01, -0.005, 0.02, 0.0, -0.01],
        "benchmark": [0.01, -0.005, 0.02, 0.0, -0.01],
        "window": 3,
    },
]


def momentum_widget(case):
    asset = case["asset"]
    if asset and all(isinstance(x, (int, float)) for x in asset):
        assets = {"asset": [float(x) for x in asset]}
    else:
        assets = {entry["name"]: entry["prices"] for entry in asset}
    return {"ranking": rotation_rank(assets, case["benchmark"], case["window"])}


def solve(matrix, vector):
    """Gaussian elimination with partial pivoting (square system)."""
    k = len(vector)
    a = [row[:] + [vector[i]] for i, row in enumerate(matrix)]
    for col in range(k):
        piv = max(range(col, k), key=lambda r: abs(a[r][col]))
        if abs(a[piv][col]) < 1e-14:
            raise ValueError("singular")
        a[col], a[piv] = a[piv], a[col]
        pv = a[col][col]
        for r in range(k):
            if r != col and a[r][col] != 0.0:
                factor = a[r][col] / pv
                for c in range(col, k + 1):
                    a[r][c] -= factor * a[col][c]
    return [a[i][k] / a[i][i] for i in range(k)]


def factor_regression_widget(case):
    returns = case["returns"]
    mkt = case["factors"]["mkt_rf"]
    smb = case["factors"]["smb"]
    hml = case["factors"]["hml"]
    n = len(returns)
    assert len(mkt) == len(smb) == len(hml) == n
    x = [[1.0, m, s, h] for m, s, h in zip(mkt, smb, hml)]
    k = 4
    xtx = [[sum(x[r][i] * x[r][j] for r in range(n)) for j in range(k)] for i in range(k)]
    xty = [sum(x[r][i] * returns[r] for r in range(n)) for i in range(k)]
    beta = solve(xtx, xty)
    y_mean = sum(returns) / n
    tss = sum((y - y_mean) ** 2 for y in returns)
    rss = sum((returns[r] - sum(beta[i] * x[r][i] for i in range(k))) ** 2 for r in range(n))
    r2 = 1.0 - rss / tss if tss > 0 else 1.0
    return {
        "alpha": beta[0],
        "beta_mkt": beta[1],
        "beta_smb": beta[2],
        "beta_hml": beta[3],
        "r2": r2,
        "n": n,
    }


def envelope(name, reference, tolerance, cases):
    return {
        "fmt": "estate.data",
        "ver": 1,
        "kind": "quant.fixture.v1",
        "updated_at": "2026-12-14T00:00:00Z",
        "data": {
            "name": name,
            "reference": reference,
            "tolerance": tolerance,
            "cases": cases,
        },
    }


def hhi_envelope():
    cases = []
    for case in HHI_CASES:
        input_value = {"weights": case["weights"]}
        if "sectors" in case:
            input_value["sectors"] = case["sectors"]
        cases.append(
            {
                "name": case["name"],
                "input": input_value,
                "expected": hhi_widget(case),
            }
        )
    return envelope(
        "widget-hhi",
        {"implementation": "python-reference", "version": "1"},
        {"atol": 0.0, "rtol": 0.0},
        cases,
    )


def rolling_envelope():
    cases = [
        {
            "name": case["name"],
            "input": {
                "asset": case["asset"],
                "benchmark": case["benchmark"],
                "window": case["window"],
            },
            "expected": rolling_widget(case),
        }
        for case in ROLLING_CASES
    ]
    return envelope(
        "widget-rolling-beta",
        {"implementation": "python-reference", "version": "1"},
        {"atol": 1e-12, "rtol": 1e-12},
        cases,
    )


BENCHMARK = [100.0, 101.0, 100.5, 102.0, 103.0, 102.5]

MOMENTUM_CASES = [
    {
        "name": "single-flat-asset",
        "asset": [100.0, 103.0, 101.0, 108.0, 111.0, 109.0],
        "benchmark": BENCHMARK,
        "window": 3,
    },
    {
        "name": "sector-rotation",
        "asset": [
            {"name": "tech", "prices": [100.0, 103.0, 101.0, 108.0, 111.0, 109.0]},
            {"name": "energy", "prices": [50.0, 51.0, 52.0, 54.0, 53.0, 56.0]},
            {"name": "health", "prices": [80.0, 79.0, 81.0, 80.0, 82.0, 81.0]},
        ],
        "benchmark": BENCHMARK,
        "window": 3,
    },
    {
        "name": "tie-by-name",
        "asset": [
            {"name": "zeta", "prices": [10.0, 11.0, 12.0, 13.0]},
            {"name": "alpha", "prices": [10.0, 11.0, 12.0, 13.0]},
        ],
        "benchmark": [10.0, 10.5, 11.0, 11.5],
        "window": 2,
    },
    {
        "name": "window-longer-than-series",
        "asset": [
            {"name": "b", "prices": [10.0, 11.0]},
            {"name": "a", "prices": [10.0, 12.0]},
        ],
        "benchmark": [10.0, 10.5],
        "window": 5,
    },
    {
        "name": "zero-benchmark-price",
        "asset": [10.0, 11.0, 12.0, 13.0],
        "benchmark": [10.0, 0.0, 12.0, 13.0],
        "window": 2,
    },
]

FACTOR_CASES = [
    {
        "name": "exact-loadings",
        "returns": [
            0.01 + 1.2 * 0.02 - 0.3 * 0.01 + 0.5 * 0.015,
            0.01 + 1.2 * -0.01 - 0.3 * 0.02 + 0.5 * -0.005,
            0.01 + 1.2 * 0.03 - 0.3 * 0.0 + 0.5 * 0.01,
            0.01 + 1.2 * 0.0 - 0.3 * -0.01 + 0.5 * 0.02,
            0.01 + 1.2 * 0.015 - 0.3 * 0.005 + 0.5 * -0.01,
            0.01 + 1.2 * -0.02 - 0.3 * 0.01 + 0.5 * 0.0,
        ],
        "factors": {
            "mkt_rf": [0.02, -0.01, 0.03, 0.0, 0.015, -0.02],
            "smb": [0.015, -0.005, 0.01, 0.02, -0.01, 0.0],
            "hml": [0.01, 0.02, 0.0, -0.01, 0.005, 0.01],
        },
    },
    {
        "name": "noisy",
        "returns": [0.012, -0.004, 0.021, 0.003, -0.011, 0.017, 0.006, -0.008],
        "factors": {
            "mkt_rf": [0.01, -0.005, 0.018, 0.002, -0.009, 0.014, 0.004, -0.006],
            "smb": [0.004, -0.002, 0.006, 0.001, -0.003, 0.005, 0.002, -0.001],
            "hml": [-0.003, 0.002, -0.005, 0.001, 0.004, -0.002, 0.0, 0.003],
        },
    },
]

TAIL_VAR_CASES = [
    {
        "name": "mixed-95",
        "returns": [
            -0.012,
            0.004,
            0.011,
            -0.003,
            0.007,
            -0.018,
            0.002,
            0.009,
            -0.006,
            0.013,
            -0.001,
            0.005,
        ],
        "confidence": 0.95,
    },
    {
        "name": "fat-left-tail-99",
        "returns": [
            0.006,
            -0.002,
            0.004,
            -0.01,
            0.008,
            -0.04,
            0.003,
            -0.05,
            0.001,
            -0.06,
            0.005,
            -0.03,
            0.002,
            0.007,
        ],
        "confidence": 0.99,
    },
    {
        "name": "median-confidence",
        "returns": [-0.02, 0.01, 0.03, -0.005, 0.015, 0.0],
        "confidence": 0.5,
    },
    {"name": "constant-zero-variance", "returns": [0.01] * 20, "confidence": 0.95},
    {"name": "three-samples", "returns": [-0.02, 0.01, 0.03], "confidence": 0.95},
    {"name": "one-sample", "returns": [0.005], "confidence": 0.95},
]

OMEGA_CASES = [
    {
        "name": "mixed-grid",
        "returns": [0.02, -0.01, 0.015, -0.005, 0.0, -0.02, 0.008],
        "thresholds": [-0.02, 0.0, 0.01, 0.02],
    },
    {"name": "all-gains-saturates", "returns": [0.01, 0.02, 0.03], "thresholds": [0.0, 0.05]},
    {"name": "all-losses-is-zero", "returns": [-0.01, -0.02], "thresholds": [0.0]},
    {"name": "every-observation-at-threshold", "returns": [0.5, 0.5, 0.5], "thresholds": [0.5, 0.0]},
    {
        "name": "single-return-covers-both-denominators",
        "returns": [0.01],
        "thresholds": [-0.01, 0.0, 0.01, 0.02],
    },
    {"name": "empty-thresholds", "returns": [0.01, -0.02], "thresholds": []},
]

STYLEBOX_CASES = [
    {"name": "small-value", "loadings": {"market": 1.0, "size": 0.8, "value": 0.6}},
    {"name": "small-blend", "loadings": {"market": 1.0, "size": 0.8, "value": 0.0}},
    {"name": "small-growth", "loadings": {"market": 1.0, "size": 0.8, "value": -0.6}},
    {"name": "mid-value", "loadings": {"market": 1.0, "size": 0.0, "value": 0.6}},
    {"name": "mid-blend-zero-vector", "loadings": {"market": 1.0, "size": 0.0, "value": 0.0}},
    {"name": "mid-growth", "loadings": {"market": 1.0, "size": 0.0, "value": -0.6}},
    {"name": "large-value", "loadings": {"market": 1.0, "size": -0.8, "value": 0.6}},
    {"name": "large-blend", "loadings": {"market": 1.0, "size": -0.8, "value": 0.0}},
    {"name": "large-growth", "loadings": {"market": 1.0, "size": -0.8, "value": -0.6}},
    {"name": "boundary-high-inclusive", "loadings": {"market": 0.9, "size": 0.25, "value": 0.25}},
    {"name": "boundary-low-inclusive", "loadings": {"market": 0.9, "size": -0.25, "value": -0.25}},
    {
        "name": "just-inside-centre",
        "loadings": {"market": 1.1, "size": 0.2499999, "value": -0.2499999},
    },
    {"name": "negative-market", "loadings": {"market": -0.5, "size": 0.3, "value": -0.3}},
    {"name": "extreme", "loadings": {"market": 1e300, "size": 4e299, "value": -4e299}},
    {"name": "subnormal", "loadings": {"market": 1e-300, "size": 1e-300, "value": -1e-300}},
    {"name": "negative-zero", "loadings": {"market": -0.0, "size": -0.0, "value": -0.0}},
]


STRESS_CASES = [
    {
        "name": "balanced@gfc-2008",
        "scenario": "gfc-2008",
        "weights": {
            "SPY": 0.40,
            "QQQ": 0.15,
            "AGG": 0.20,
            "TLT": 0.05,
            "GLD": 0.05,
            "EFA": 0.10,
            "HYG": 0.05,
        },
    },
    {
        "name": "all-equity@covid-2020",
        "scenario": "covid-2020",
        "weights": {"SPY": 0.50, "QQQ": 0.20, "EFA": 0.30},
    },
    {
        "name": "short-market@rates-2022",
        "scenario": "rates-2022",
        "weights": {"SPY": -0.50, "AGG": 0.50, "TLT": 0.25},
    },
    {
        "name": "partial-zero-fill@gfc-2008",
        "scenario": "gfc-2008",
        "weights": {"TLT": 0.50, "SPY": 0.25, "GLD": 0.25},
    },
    {"name": "empty-weights@covid-2020", "scenario": "covid-2020", "weights": {}},
    {
        "name": "all-zero@rates-2022",
        "scenario": "rates-2022",
        "weights": {asset: 0.0 for asset in ["SPY", "QQQ", "AGG", "TLT", "GLD", "EFA", "HYG"]},
    },
]


def stress_widget(case):
    """Align named weights with the scenario's assets, then replay."""
    scenario = next(s for s in STRESS_SCENARIOS if s["name"] == case["scenario"])
    weights = [case["weights"].get(asset, 0.0) for asset in scenario["assets"]]
    return stress_replay(weights, scenario["shocks"])


ATTRIBUTION_CASES = [
    (
        "morningstar-two-sector-worked-example",
        [0.5, 0.5],
        [0.4, 0.6],
        [0.12, 0.01],
        [0.10, 0.02],
    ),
    (
        # A sector held only by the portfolio: benchmark weight 0.
        "zero-benchmark-weight",
        [0.3, 0.7],
        [0.0, 1.0],
        [0.05, 0.02],
        [0.03, 0.01],
    ),
    (
        # Sectors present on one side only, aligned to zero on the other.
        "one-sided-sectors",
        [1.0, 0.0],
        [0.0, 1.0],
        [0.04, 0.0],
        [0.0, 0.02],
    ),
    ("zero-returns", [0.6, 0.4], [0.4, 0.6], [0.0, 0.0], [0.0, 0.0]),
    ("empty-slices", [], [], [], []),
]


FRONTIER_CASES = [
    ("spy-qqq-agg-5-points", SPY_QQQ_AGG_MU, SPY_QQQ_AGG_COV, 5),
    ("two-asset-analytic", [0.10, 0.20], [[0.04, 0.02], [0.02, 0.09]], 4),
    ("single-asset-3-points", [0.01], [[0.04]], 3),
    (
        "three-asset-1-point",
        [0.05, 0.08, 0.03],
        [[0.02, 0.006, 0.004], [0.006, 0.05, 0.01], [0.004, 0.01, 0.03]],
        1,
    ),
    (
        "three-asset-0-points",
        [0.05, 0.08, 0.03],
        [[0.02, 0.006, 0.004], [0.006, 0.05, 0.01], [0.004, 0.01, 0.03]],
        0,
    ),
]


def momentum_envelope():
    cases = [
        {
            "name": case["name"],
            "input": {
                "asset": case["asset"],
                "benchmark": case["benchmark"],
                "window": case["window"],
            },
            "expected": momentum_widget(case),
        }
        for case in MOMENTUM_CASES
    ]
    return envelope(
        "widget-momentum",
        {"implementation": "python-reference", "version": "1"},
        {"atol": 1e-12, "rtol": 1e-12},
        cases,
    )


def factor_regression_envelope():
    cases = [
        {
            "name": case["name"],
            "input": {
                "returns": case["returns"],
                "factors": case["factors"],
            },
            "expected": factor_regression_widget(case),
        }
        for case in FACTOR_CASES
    ]
    return envelope(
        "widget-factor-regression",
        {"implementation": "python-reference", "version": "1"},
        {"atol": 1e-10, "rtol": 1e-10},
        cases,
    )


def tail_var_envelope():
    cases = [
        {
            "name": case["name"],
            "input": {"returns": case["returns"], "confidence": case["confidence"]},
            "expected": tail_var_widget(case),
        }
        for case in TAIL_VAR_CASES
    ]
    return envelope(
        "widget-tail-var",
        {"implementation": "python-reference", "version": "1"},
        {"atol": 1e-7, "rtol": 1e-9},
        cases,
    )


def omega_envelope():
    cases = [
        {
            "name": case["name"],
            "input": {"returns": case["returns"], "thresholds": case["thresholds"]},
            "expected": omega_widget(case),
        }
        for case in OMEGA_CASES
    ]
    return envelope(
        "widget-omega",
        {"implementation": "python-reference", "version": "1"},
        {"atol": 1e-12, "rtol": 1e-12},
        cases,
    )


def stylebox_envelope():
    cases = [
        {
            "name": case["name"],
            "input": {"loadings": case["loadings"]},
            "expected": stylebox_widget(case),
        }
        for case in STYLEBOX_CASES
    ]
    return envelope(
        "widget-stylebox",
        {"implementation": "python-reference", "version": "1"},
        {"atol": 0.0, "rtol": 0.0},
        cases,
    )


def stress_envelope():
    cases = [
        {
            "name": case["name"],
            "input": {"weights": case["weights"], "scenario": case["scenario"]},
            "expected": stress_widget(case),
        }
        for case in STRESS_CASES
    ]
    return envelope(
        "widget-stress",
        {"implementation": "python-reference", "version": "1"},
        {"atol": 1e-12, "rtol": 1e-12},
        cases,
    )


def attribution_envelope():
    cases = [
        {
            "name": name,
            "input": {
                "portfolio_weights": pw,
                "benchmark_weights": bw,
                "portfolio_returns": pr,
                "benchmark_returns": br,
            },
            "expected": brinson(pw, bw, pr, br),
        }
        for name, pw, bw, pr, br in ATTRIBUTION_CASES
    ]
    return envelope(
        "widget-attribution",
        {"implementation": "python-reference", "version": "1"},
        {"atol": 1e-12, "rtol": 1e-12},
        cases,
    )


def frontier_envelope():
    cases = [
        {
            "name": name,
            "input": {"mu": mu, "cov": cov, "n_points": n_points},
            "expected": {"points": frontier_points(mu, cov, n_points)},
        }
        for name, mu, cov, n_points in FRONTIER_CASES
    ]
    return envelope(
        "widget-frontier",
        {"implementation": "python-reference", "version": "1"},
        {"atol": 1e-12, "rtol": 1e-12},
        cases,
    )


TANGENCY_CASES = [
    ("spy-qqq-agg", SPY_QQQ_AGG_MU, SPY_QQQ_AGG_COV, RF_DAILY),
    ("two-asset", [0.10, 0.20], [[0.04, 0.02], [0.02, 0.09]], 0.03),
    ("single-asset", [0.01], [[0.04]], 0.002),
    ("rf-above-all-returns", [0.01, 0.02], [[0.09, 0.01], [0.01, 0.04]], 0.05),
]


def tangency_widget(mu, cov, rf):
    """Tangency portfolio stats from the independent frontier reference."""
    weights, _max_sharpe = tangency(mu, cov, rf)
    n = len(mu)
    ret = dot(weights, mu)
    w_cov = [sum(cov[j][k] * weights[k] for k in range(n)) for j in range(n)]
    var = dot(weights, w_cov)
    sd = math.sqrt(max(var, 0.0))
    sharpe_annual = (ret - rf) / sd * math.sqrt(TRADING_DAYS) if sd > 0.0 else 0.0
    return {
        "weights": weights,
        "expected_return": ret,
        "variance": var,
        "sharpe_annual": sharpe_annual,
    }


def tangency_envelope():
    cases = [
        {
            "name": name,
            "input": {"mu": mu, "cov": cov, "rf": rf},
            "expected": tangency_widget(mu, cov, rf),
        }
        for name, mu, cov, rf in TANGENCY_CASES
    ]
    return envelope(
        "widget-tangency",
        {"implementation": "python-reference", "version": "1"},
        {"atol": 1e-12, "rtol": 1e-12},
        cases,
    )


FRONTIER_WEIGHTS_CASES = [
    ("spy-qqq-agg-targets", SPY_QQQ_AGG_MU, SPY_QQQ_AGG_COV, [0.0002, 0.0004, 0.0006]),
    ("two-asset-targets", [0.10, 0.20], [[0.04, 0.02], [0.02, 0.09]], [0.10, 0.15, 0.20]),
    (
        "three-asset-single-target",
        [0.05, 0.08, 0.03],
        [[0.02, 0.006, 0.004], [0.006, 0.05, 0.01], [0.004, 0.01, 0.03]],
        [0.06],
    ),
    ("empty-targets", [0.05, 0.08], [[0.02, 0.006], [0.006, 0.05]], []),
]


def frontier_weights_widget(mu, cov, targets):
    """Merton closed form, evaluated independently of the Rust module."""
    if not targets:
        return {"points": []}
    n = len(mu)
    x1 = solve(cov, [1.0] * n)
    x2 = solve(cov, mu)
    a = sum(x1)
    b = dot(mu, x1)
    c = dot(mu, x2)
    d = a * c - b * b
    points = []
    for target in targets:
        w = [
            ((c - target * b) / d) * o + ((target * a - b) / d) * q
            for o, q in zip(x1, x2)
        ]
        ret = dot(w, mu)
        w_cov = [sum(cov[j][k] * w[k] for k in range(n)) for j in range(n)]
        var = dot(w, w_cov)
        points.append({"target": ret, "variance": var, "weights": w})
    return {"points": points}


def frontier_weights_envelope():
    cases = [
        {
            "name": name,
            "input": {"mu": mu, "cov": cov, "targets": targets},
            "expected": frontier_weights_widget(mu, cov, targets),
        }
        for name, mu, cov, targets in FRONTIER_WEIGHTS_CASES
    ]
    return envelope(
        "widget-frontier-weights",
        {"implementation": "python-reference", "version": "1"},
        {"atol": 1e-12, "rtol": 1e-12},
        cases,
    )


STRESS_SHOCKS_CASES = [
    (
        "balanced-gfc-2008",
        [0.40, 0.15, 0.20, 0.05, 0.05, 0.10, 0.05],
        [-0.55, -0.54, 0.04, 0.25, 0.20, -0.60, -0.30],
    ),
    (
        "short-market-rates-2022",
        [-0.50, 0.50, 0.25],
        [-0.25360574, -0.15728155, -0.30457383],
    ),
    ("single-asset", [1.0], [-0.2]),
    ("zero-weights", [0.0, 0.0], [-0.1, 0.05]),
    ("empty", [], []),
]


def stress_shocks_envelope():
    cases = [
        {
            "name": name,
            "input": {"weights": weights, "shocks": shocks},
            "expected": stress_replay(weights, shocks),
        }
        for name, weights, shocks in STRESS_SHOCKS_CASES
    ]
    return envelope(
        "widget-stress-shocks",
        {"implementation": "python-reference", "version": "1"},
        {"atol": 1e-12, "rtol": 1e-12},
        cases,
    )


MOMENTUM_SIGNAL_CASES = [
    (
        "ratio-window-3",
        [100.0, 103.0, 101.0, 108.0, 111.0, 109.0],
        [100.0, 101.0, 100.5, 102.0, 103.0, 102.5],
        3,
    ),
    ("window-zero", [10.0, 11.0, 12.0], [10.0, 10.5, 11.0], 0),
    ("window-equals-series", [10.0, 11.0, 12.0], [10.0, 10.5, 11.0], 3),
    ("unequal-lengths", [10.0, 11.0, 12.0, 13.0, 14.0], [10.0, 10.5, 11.0], 2),
    ("zero-benchmark-base", [10.0, 11.0, 12.0, 13.0], [10.0, 0.0, 12.0, 13.0], 2),
    ("zero-benchmark-current", [10.0, 11.0, 12.0, 13.0], [10.0, 11.0, 0.0, 13.0], 2),
    ("identical-series", [10.0, 12.0, 14.0], [10.0, 12.0, 14.0], 2),
    ("empty", [], [], 3),
]


def momentum_signal_envelope():
    cases = [
        {
            "name": name,
            "input": {"asset": asset, "benchmark": benchmark, "window": window},
            "expected": {
                "relative_strength": relative_strength(asset, benchmark, window),
                "signal": momentum_signal(asset, benchmark, window),
            },
        }
        for name, asset, benchmark, window in MOMENTUM_SIGNAL_CASES
    ]
    return envelope(
        "widget-momentum-signal",
        {"implementation": "python-reference", "version": "1"},
        {"atol": 1e-12, "rtol": 1e-12},
        cases,
    )


def main():
    envelopes = {
        "widget-hhi.json": hhi_envelope(),
        "widget-rolling-beta.json": rolling_envelope(),
        "widget-momentum.json": momentum_envelope(),
        "widget-factor-regression.json": factor_regression_envelope(),
        "widget-tail-var.json": tail_var_envelope(),
        "widget-omega.json": omega_envelope(),
        "widget-stylebox.json": stylebox_envelope(),
        "widget-stress.json": stress_envelope(),
        "widget-attribution.json": attribution_envelope(),
        "widget-frontier.json": frontier_envelope(),
        "widget-tangency.json": tangency_envelope(),
        "widget-frontier-weights.json": frontier_weights_envelope(),
        "widget-stress-shocks.json": stress_shocks_envelope(),
        "widget-momentum-signal.json": momentum_signal_envelope(),
    }
    if "--write" in sys.argv:
        for name, value in envelopes.items():
            (FIXTURES / name).write_text(
                json.dumps(value, indent=1, sort_keys=True) + "\n", encoding="utf-8"
            )
            print(f"wrote {FIXTURES / name}")
    else:
        print(json.dumps(envelopes, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
