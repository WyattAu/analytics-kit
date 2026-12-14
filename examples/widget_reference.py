#!/usr/bin/env python3
"""Independent references for the HHI and rolling-beta widget fixtures (WS-D).

Pure Python, standard library only, sharing no code with the Rust
implementation (NUMERIC-STANDARD NS-27). The HHI reference normalises
relative weights to basis points with integer arithmetic and the DOJ
overlay; the rolling reference computes population moments directly.

Usage:
    python3 examples/widget_reference.py            # print the envelopes
    python3 examples/widget_reference.py --write    # write the fixtures
"""

import json
import math
import sys
from pathlib import Path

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


def main():
    envelopes = {
        "widget-hhi.json": hhi_envelope(),
        "widget-rolling-beta.json": rolling_envelope(),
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
