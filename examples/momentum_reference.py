#!/usr/bin/env python3
"""Independent reference for the A-12 momentum fixture (N-02, NS-27).

Pure Python, standard library only, sharing no code with the Rust
implementation. The reference evaluates relative strength as the ratio
of the two cumulative gross returns,

    RS_i = (asset[i] / asset[i - window]) / (benchmark[i] / benchmark[i - window]) - 1

while the Rust implementation evaluates the same ratio through the two
simple returns; agreement is the acceptance gate.

Usage:
    python3 examples/momentum_reference.py            # print the envelope
    python3 examples/momentum_reference.py --write    # write the fixture
"""

import json
import sys
from pathlib import Path

FIXTURES = Path(__file__).resolve().parent.parent / "tests" / "fixtures"


def relative_strength(asset, benchmark, window):
    """Rolling ratio-of-cumulative-returns series."""
    n = min(len(asset), len(benchmark))
    if window == 0 or n <= window:
        return []
    out = []
    for i in range(window, n):
        base_a = asset[i - window]
        base_b = benchmark[i - window]
        if base_b == 0.0 or benchmark[i] == 0.0:
            out.append(0.0)  # L-1: zero benchmark denominator is defined
            continue
        out.append((asset[i] / base_a) / (benchmark[i] / base_b) - 1.0)
    return out


def momentum_signal(asset, benchmark, window):
    series = relative_strength(asset, benchmark, window)
    return series[-1] if series else 0.0


def rotation_rank(assets, benchmark, window):
    scored = [
        (name, momentum_signal(prices, benchmark, window))
        for name, prices in assets.items()
    ]
    # descending score, ties by name ascending
    return [[name, score] for name, score in sorted(scored, key=lambda p: (-p[1], p[0]))]


CASES = [
    {
        "name": "ratio-window-3",
        "assets": {
            "tech": [100.0, 103.0, 101.0, 108.0, 111.0, 109.0],
            "energy": [50.0, 51.0, 52.0, 54.0, 53.0, 56.0],
        },
        "benchmark": [100.0, 101.0, 100.5, 102.0, 103.0, 102.5],
        "window": 3,
    },
    {
        "name": "tie-by-name",
        "assets": {
            "zeta": [10.0, 11.0, 12.0, 13.0],
            "alpha": [10.0, 11.0, 12.0, 13.0],
        },
        "benchmark": [10.0, 10.5, 11.0, 11.5],
        "window": 2,
    },
    {
        "name": "zero-benchmark-base",
        "assets": {"only": [10.0, 11.0, 12.0, 13.0]},
        "benchmark": [10.0, 0.0, 12.0, 13.0],
        "window": 2,
    },
    {
        "name": "zero-benchmark-current",
        "assets": {"only": [10.0, 11.0, 12.0, 13.0]},
        "benchmark": [10.0, 11.0, 0.0, 13.0],
        "window": 2,
    },
    {
        "name": "unequal-lengths",
        "assets": {"long": [10.0, 11.0, 12.0, 13.0, 14.0]},
        "benchmark": [10.0, 10.5, 11.0],
        "window": 2,
    },
    {
        "name": "window-equals-series",
        "assets": {"only": [10.0, 11.0, 12.0]},
        "benchmark": [10.0, 10.5, 11.0],
        "window": 3,
    },
    {
        "name": "window-zero",
        "assets": {"only": [10.0, 11.0, 12.0]},
        "benchmark": [10.0, 10.5, 11.0],
        "window": 0,
    },
    {
        "name": "empty-series",
        "assets": {"only": []},
        "benchmark": [],
        "window": 3,
    },
]


def case_expected(case):
    assets, benchmark, window = case["assets"], case["benchmark"], case["window"]
    return {
        "relative_strength": {
            name: relative_strength(prices, benchmark, window)
            for name, prices in assets.items()
        },
        "signal": {
            name: momentum_signal(prices, benchmark, window)
            for name, prices in assets.items()
        },
        "ranking": rotation_rank(assets, benchmark, window),
    }


def envelope():
    cases = [
        {
            "name": case["name"],
            "input": {
                "assets": case["assets"],
                "benchmark": case["benchmark"],
                "window": case["window"],
            },
            "expected": case_expected(case),
        }
        for case in CASES
    ]
    return {
        "fmt": "estate.data",
        "ver": 1,
        "kind": "quant.fixture.v1",
        "updated_at": "2026-12-19T00:00:00Z",
        "data": {
            "name": "momentum-rotation",
            "reference": {"implementation": "python-reference", "version": "1"},
            "tolerance": {"atol": 1e-12, "rtol": 1e-12},
            "cases": cases,
        },
    }


def main():
    value = envelope()
    if "--write" in sys.argv:
        path = FIXTURES / "momentum-rotation.json"
        path.write_text(json.dumps(value, indent=1) + "\n", encoding="utf-8")
        print(f"wrote {path}")
    else:
        print(json.dumps(value, indent=1))


if __name__ == "__main__":
    main()
