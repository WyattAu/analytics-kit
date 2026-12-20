#!/usr/bin/env python3
"""Independent references for the WS-D widget fixtures.

Pure Python, standard library only, sharing no code with the Rust
implementation (NUMERIC-STANDARD NS-27). Each widget reference
re-uses the module-level reference for its WS-C function (momentum,
overlap, frontier, stress, stylebox, attribution, Cornish-Fisher VaR)
plus the HHI normalization/DOJ overlay and the rolling population
moments defined here.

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
from frontier_reference import frontier_points as frontier_points_reference
from momentum_reference import momentum_signal, rotation_rank
from overlap_reference import UNIVERSE, jaccard, matrix, normalize, weighted_overlap
from stress_reference import by_name, replay as stress_replay
from stylebox_reference import classify as stylebox_classify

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


# --- WS-D expansion widgets ------------------------------------------

OMEGA_SATURATED = sys.float_info.max


def omega_value(returns, threshold):
    """Keating-Shadwick omega with the documented L-1 saturation."""
    if not returns:
        return None  # JSON cannot carry the NaN the source returns (NS-23)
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
    return ratio if ratio <= OMEGA_SATURATED else OMEGA_SATURATED


def omega_widget(case):
    surface = [
        [threshold, omega_value(case["returns"], threshold)]
        for threshold in case["thresholds"]
    ]
    return {"surface": surface}


def overlap_widget(case):
    holdings = [entry["holdings"] for entry in case["portfolios"]]
    norm = [normalize(h) for h in holdings]
    return {
        "jaccard": matrix(holdings, jaccard),
        "weighted": matrix(norm, weighted_overlap),
    }


def frontier_widget(case):
    points = frontier_points_reference(case["mu"], case["cov"], case["n_points"])
    return {"points": points}


def stress_widget(case):
    scenario = by_name(case["scenario"])
    weights = case.get("weights")
    if weights is None:
        weights = [0.0] * len(scenario["assets"])
        for name, weight in case["holdings"]:
            weights[scenario["assets"].index(name)] += weight
    return stress_replay(weights, scenario["shocks"])


def attribution_widget(case):
    return brinson(
        case["portfolio_weights"],
        case["benchmark_weights"],
        case["portfolio_returns"],
        case["benchmark_returns"],
    )


def stylebox_widget(case):
    cell = stylebox_classify(case["market"], case["size"], case["value"])
    size = cell["size"]
    style = cell["style"]
    return {"size": size, "style": style, "name": f"{style}-{size}"}


def tail_var_widget(case):
    return cf_var_expected(case["returns"], case["confidence"])


OVERLAP_CASES = [
    {
        "name": "two-etf",
        "portfolios": [
            {"name": "SPY", "holdings": UNIVERSE["SPY"]},
            {"name": "QQQ", "holdings": UNIVERSE["QQQ"]},
        ],
    },
    {
        "name": "four-etf-cross-asset",
        "portfolios": [
            {"name": "IWM", "holdings": UNIVERSE["IWM"]},
            {"name": "EFA", "holdings": UNIVERSE["EFA"]},
            {"name": "AGG", "holdings": UNIVERSE["AGG"]},
            {"name": "GLD", "holdings": UNIVERSE["GLD"]},
        ],
    },
    {
        "name": "identical-pair",
        "portfolios": [
            {"name": "SPY", "holdings": UNIVERSE["SPY"]},
            {"name": "SPY-again", "holdings": UNIVERSE["SPY"]},
        ],
    },
    {
        "name": "single-portfolio",
        "portfolios": [{"name": "GLD", "holdings": UNIVERSE["GLD"]}],
    },
    {
        "name": "unit-invariance",
        "portfolios": [
            {"name": "SPY-percent", "holdings": UNIVERSE["SPY"]},
            {
                "name": "SPY-fraction",
                "holdings": {t: w / 100.0 for t, w in UNIVERSE["SPY"].items()},
            },
        ],
    },
]

FRONTIER_CASES = [
    {
        "name": "two-asset-5-points",
        "mu": [0.0004, 0.0008],
        "cov": [[0.0001, 0.00002], [0.00002, 0.0004]],
        "n_points": 5,
    },
    {
        "name": "single-point",
        "mu": [0.0004, 0.0008],
        "cov": [[0.0001, 0.00002], [0.00002, 0.0004]],
        "n_points": 1,
    },
    {
        "name": "zero-points",
        "mu": [0.0004, 0.0008],
        "cov": [[0.0001, 0.00002], [0.00002, 0.0004]],
        "n_points": 0,
    },
    {
        "name": "three-asset",
        "mu": [0.0003, 0.0006, 0.0009],
        "cov": [
            [0.0002, 0.00005, -0.00001],
            [0.00005, 0.0003, 0.00004],
            [-0.00001, 0.00004, 0.0001],
        ],
        "n_points": 4,
    },
    {
        "name": "one-asset",
        "mu": [0.0005],
        "cov": [[0.0004]],
        "n_points": 3,
    },
]

STRESS_CASES = [
    {"name": "balanced@gfc-2008", "scenario": "gfc-2008",
     "weights": [0.40, 0.15, 0.20, 0.05, 0.05, 0.10, 0.05]},
    {"name": "all-equity@gfc-2008", "scenario": "gfc-2008",
     "weights": [0.50, 0.20, 0.0, 0.0, 0.0, 0.30, 0.0]},
    {"name": "bonds-only@covid-2020", "scenario": "covid-2020",
     "weights": [0.0, 0.0, 0.70, 0.30, 0.0, 0.0, 0.0]},
    {"name": "all-zero@covid-2020", "scenario": "covid-2020",
     "weights": [0.0] * 7},
    {"name": "single-spy@rates-2022", "scenario": "rates-2022",
     "weights": [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]},
    {"name": "factor-long-mkt@gfc-2008-factor", "scenario": "gfc-2008-factor",
     "weights": [1.2, 0.3, -0.4]},
    {"name": "factor-leveraged@rates-2022-factor", "scenario": "rates-2022-factor",
     "weights": [1.5, -0.5, 0.2]},
]

ATTRIBUTION_CASES = [
    {
        "name": "three-sector",
        "portfolio_weights": [0.5, 0.3, 0.2],
        "benchmark_weights": [0.4, 0.4, 0.2],
        "portfolio_returns": [0.02, 0.01, -0.005],
        "benchmark_returns": [0.015, 0.008, -0.004],
    },
    {
        "name": "zero-benchmark-weight",
        "portfolio_weights": [0.1, 0.9],
        "benchmark_weights": [0.0, 1.0],
        "portfolio_returns": [0.03, 0.01],
        "benchmark_returns": [0.02, 0.012],
    },
    {
        "name": "identical-portfolio",
        "portfolio_weights": [0.5, 0.5],
        "benchmark_weights": [0.5, 0.5],
        "portfolio_returns": [0.01, 0.02],
        "benchmark_returns": [0.01, 0.02],
    },
    {
        "name": "single-sector",
        "portfolio_weights": [1.0],
        "benchmark_weights": [1.0],
        "portfolio_returns": [-0.03],
        "benchmark_returns": [-0.02],
    },
]

STYLEBOX_CASES = [
    {"name": "small-value", "market": 1.0, "size": 0.8, "value": 0.6},
    {"name": "mid-blend-zero", "market": 1.0, "size": 0.0, "value": 0.0},
    {"name": "large-growth", "market": 1.0, "size": -0.8, "value": -0.6},
    {"name": "boundary-high-inclusive", "market": 0.9, "size": 0.25, "value": 0.25},
    {"name": "boundary-low-inclusive", "market": 0.9, "size": -0.25, "value": -0.25},
    {"name": "just-inside-centre", "market": 1.1, "size": 0.2499999, "value": -0.2499999},
    {"name": "negative-market", "market": -0.5, "size": 0.3, "value": -0.3},
    {"name": "leveraged-market", "market": 2.5, "size": -0.4, "value": 0.7},
]

OMEGA_CASES = [
    {
        "name": "mixed",
        "returns": [0.02, 0.01, -0.01, 0.03, -0.02],
        "thresholds": [-0.05, -0.02, 0.0, 0.01, 0.02, 0.05],
    },
    {
        "name": "all-gains-saturated",
        "returns": [0.01, 0.02, 0.03],
        "thresholds": [0.0],
    },
    {
        "name": "all-losses-zero",
        "returns": [-0.01, -0.02],
        "thresholds": [0.0],
    },
    {
        "name": "all-at-threshold",
        "returns": [0.5, 0.5],
        "thresholds": [0.5],
    },
    {
        "name": "empty-returns",
        "returns": [],
        "thresholds": [0.0, 0.01],
    },
    {
        "name": "empty-thresholds",
        "returns": [0.01],
        "thresholds": [],
    },
]

TAIL_VAR_CASES = [
    {
        "name": "normal-60",
        "returns": [
            0.0041, -0.0062, 0.0093, -0.0018, 0.0114, -0.0087, 0.0033, 0.0061,
            -0.0102, 0.0025, -0.0044, 0.0121, 0.0007, -0.0071, 0.0058, -0.0029,
            0.0089, 0.0012, -0.0095, 0.0046, 0.0103, -0.0038, -0.0053, 0.0069,
            0.0021, -0.0113, 0.0074, 0.0003, -0.0026, 0.0097, -0.0081, 0.0052,
            0.0036, -0.0049, 0.0108, -0.0015, 0.0063, -0.0098, 0.0028, 0.0084,
            -0.0057, 0.0019, 0.0110, -0.0032, 0.0041, -0.0076, 0.0091, 0.0009,
            -0.0106, 0.0055, 0.0031, -0.0022, 0.0079, -0.0068, 0.0014, 0.0100,
            -0.0041, 0.0066, -0.0088, 0.0024,
        ],
        "confidence": 0.95,
    },
    {
        "name": "skewed-loss-tail",
        "returns": [
            0.008, 0.005, 0.012, 0.003, 0.009, 0.006, 0.011, 0.004,
            0.007, 0.002, 0.010, 0.005, 0.008, 0.003, 0.013, 0.006,
            -0.038, 0.004, 0.009, 0.005,
        ],
        "confidence": 0.95,
    },
    {
        "name": "constant-series",
        "returns": [0.01] * 20,
        "confidence": 0.95,
    },
    {
        "name": "single-return",
        "returns": [0.005],
        "confidence": 0.975,
    },
    {
        "name": "high-confidence",
        "returns": [
            0.003, -0.007, 0.011, -0.002, 0.006, -0.012, 0.008, 0.001,
            -0.005, 0.009, 0.004, -0.009, 0.010, -0.001, 0.005, -0.003,
        ],
        "confidence": 0.99,
    },
]


def overlap_envelope():
    cases = [
        {
            "name": case["name"],
            "input": {"portfolios": case["portfolios"]},
            "expected": overlap_widget(case),
        }
        for case in OVERLAP_CASES
    ]
    return envelope(
        "widget-overlap",
        {"implementation": "python-reference", "version": "1"},
        {"atol": 1e-12, "rtol": 1e-12},
        cases,
    )


def frontier_envelope():
    cases = [
        {
            "name": case["name"],
            "input": {"mu": case["mu"], "cov": case["cov"], "n_points": case["n_points"]},
            "expected": frontier_widget(case),
        }
        for case in FRONTIER_CASES
    ]
    return envelope(
        "widget-frontier",
        {"implementation": "python-reference", "version": "1"},
        {"atol": 1e-12, "rtol": 1e-12},
        cases,
    )


def stress_envelope():
    cases = []
    for case in STRESS_CASES:
        input_value = {"scenario": case["scenario"]}
        input_value["weights"] = case["weights"]
        cases.append(
            {
                "name": case["name"],
                "input": input_value,
                "expected": stress_widget(case),
            }
        )
    return envelope(
        "widget-stress",
        {"implementation": "python-reference", "version": "1"},
        {"atol": 1e-12, "rtol": 1e-12},
        cases,
    )


def attribution_envelope():
    cases = [
        {
            "name": case["name"],
            "input": {
                "portfolio_weights": case["portfolio_weights"],
                "benchmark_weights": case["benchmark_weights"],
                "portfolio_returns": case["portfolio_returns"],
                "benchmark_returns": case["benchmark_returns"],
            },
            "expected": attribution_widget(case),
        }
        for case in ATTRIBUTION_CASES
    ]
    return envelope(
        "widget-attribution",
        {"implementation": "python-reference", "version": "1"},
        {"atol": 1e-12, "rtol": 1e-12},
        cases,
    )


def stylebox_envelope():
    cases = [
        {
            "name": case["name"],
            "input": {"market": case["market"], "size": case["size"], "value": case["value"]},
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


def main():
    envelopes = {
        "widget-hhi.json": hhi_envelope(),
        "widget-rolling-beta.json": rolling_envelope(),
        "widget-momentum.json": momentum_envelope(),
        "widget-factor-regression.json": factor_regression_envelope(),
        "widget-overlap.json": overlap_envelope(),
        "widget-frontier.json": frontier_envelope(),
        "widget-stress.json": stress_envelope(),
        "widget-attribution.json": attribution_envelope(),
        "widget-stylebox.json": stylebox_envelope(),
        "widget-omega.json": omega_envelope(),
        "widget-tail-var.json": tail_var_envelope(),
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
