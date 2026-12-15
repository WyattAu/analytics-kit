#!/usr/bin/env python3
"""Independent reference for the Brinson-Fachler attribution fixture (A-09).

Pure Python, standard library only: the Brinson-Fachler decomposition is
re-implemented here directly from the published formulas and shares no
code with the Rust implementation, so the fixture is a differential test
(NUMERIC-STANDARD NS-27).

Formula variant (Brinson & Fachler, "Measuring Non-US Equity Portfolio
Performance", Journal of Portfolio Management 11(3), 1985):

    allocation_i  = (wp_i - wb_i) * (rb_i - Rb)
    selection_i   = wb_i * (rp_i - rb_i)
    interaction_i = (wp_i - wb_i) * (rp_i - rb_i)

with Rb = sum(wb_i * rb_i) and Rp = sum(wp_i * rp_i). For weights that
sum to the same total the three effects sum to Rp - Rb.

The first case is the two-sector worked example reproduced in the
Finantrix article "Performance Attribution: Brinson Models and
Formulas" (2024-11-10), after the Morningstar Equity Performance
Attribution Methodology (data as of 2011-05-31): technology 40%
benchmark / 50% portfolio returning 10.0% / 12.0%, utilities 60% / 50%
returning 2.0% / 1.0%. Benchmark total 5.2%, portfolio total 6.5%,
active 1.3 points; allocation +0.80, selection +0.20, interaction +0.30.

Usage:
    python3 examples/attribution_reference.py            # print the envelope
    python3 examples/attribution_reference.py --write    # write the fixture
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIXTURE = ROOT / "tests" / "fixtures" / "brinson.json"

SOURCE = (
    "Brinson & Fachler 1985 (JPM 11(3)); first case: Finantrix "
    "'Performance Attribution: Brinson Models and Formulas' (2024-11-10) "
    "after Morningstar Equity Performance Attribution Methodology "
    "(data as of 2011-05-31)"
)

# (name, portfolio_weights, benchmark_weights, portfolio_returns,
#  benchmark_returns)
CASES = [
    (
        "morningstar-two-sector-worked-example",
        [0.5, 0.5],
        [0.4, 0.6],
        [0.12, 0.01],
        [0.10, 0.02],
    ),
    (
        # A sector held only by the portfolio: benchmark weight 0.
        # L-1: no division by the benchmark weight, output stays finite.
        "zero-benchmark-weight",
        [0.3, 0.7],
        [0.0, 1.0],
        [0.05, 0.02],
        [0.03, 0.01],
    ),
    (
        # Sectors present on one side only, aligned to zero weight on the
        # other side: portfolio holds A, benchmark holds B.
        "one-sided-sectors",
        [1.0, 0.0],
        [0.0, 1.0],
        [0.04, 0.0],
        [0.0, 0.02],
    ),
    (
        "zero-returns",
        [0.6, 0.4],
        [0.4, 0.6],
        [0.0, 0.0],
        [0.0, 0.0],
    ),
]


def brinson(pw, bw, pr, br):
    """Brinson-Fachler decomposition, written from the formulas."""
    assert len(pw) == len(bw) == len(pr) == len(br)
    benchmark_total = sum(w * r for w, r in zip(bw, br))
    portfolio_total = sum(w * r for w, r in zip(pw, pr))
    allocation = 0.0
    selection = 0.0
    interaction = 0.0
    for wp, wb, rp, rb in zip(pw, bw, pr, br):
        allocation += (wp - wb) * (rb - benchmark_total)
        selection += wb * (rp - rb)
        interaction += (wp - wb) * (rp - rb)
    return {
        "allocation": allocation,
        "selection": selection,
        "interaction": interaction,
        "total_active": portfolio_total - benchmark_total,
        "portfolio_return": portfolio_total,
        "benchmark_return": benchmark_total,
    }


def envelope():
    cases = []
    for name, pw, bw, pr, br in CASES:
        cases.append(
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
        )
    return {
        "fmt": "estate.data",
        "ver": 1,
        "kind": "quant.fixture.v1",
        "data": {
            "name": "brinson-fachler",
            "source": SOURCE,
            "reference": {"implementation": "python-reference", "version": "1"},
            "tolerance": {"atol": 1e-12, "rtol": 1e-12},
            "cases": cases,
        },
    }


def main():
    text = json.dumps(envelope(), indent=1) + "\n"
    if "--write" in sys.argv:
        FIXTURE.write_text(text)
        print(f"wrote {FIXTURE}")
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    main()
