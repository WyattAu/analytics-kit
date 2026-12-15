#!/usr/bin/env python3
"""Independent reference for the overlap-matrix fixture (A-11).

Pure Python, standard library only: Jaccard, weighted overlap, and the
two overlap matrices are re-implemented here from the documented
definitions and share no code with the Rust implementation, so the
fixture is a differential test (NUMERIC-STANDARD NS-27).

The portfolios are a small subset of the estate 89-ETF universe
(`etf-database.json` top-holdings sleeves, weights in percent, duplicate
tickers summed). Every dict below is kept ticker-sorted so the
summation order matches the Rust `BTreeMap` iteration order. The matrix
normalizes each portfolio to fractions before scoring, so the same
sleeve in percent and in fractions scores identically.

Usage:
    python3 examples/overlap_reference.py            # print the envelope
    python3 examples/overlap_reference.py --write    # write the fixture
"""

import json
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIXTURE = ROOT / "tests" / "fixtures" / "overlap-matrix.json"

# Subset of the 89-ETF universe (top-holdings sleeves, percent weights).
UNIVERSE = {
    "SPY": {
        "AAPL": 7.1,
        "AMZN": 3.8,
        "AVGO": 1.8,
        "BRK.B": 2.0,
        "GOOGL": 2.1,
        "LLY": 1.5,
        "META": 2.6,
        "MSFT": 6.8,
        "NVDA": 5.9,
        "TSLA": 1.4,
    },
    "QQQ": {
        "AAPL": 8.5,
        "AMZN": 5.1,
        "AVGO": 3.8,
        "COST": 2.4,
        "GOOGL": 3.2,
        "META": 4.2,
        "MSFT": 7.8,
        "NFLX": 2.1,
        "NVDA": 9.2,
        "TSLA": 3.5,
    },
    "IWM": {
        "ARCB": 0.3,
        "CALX": 0.3,
        "CARG": 0.5,
        "CW": 0.4,
        "ENS": 0.3,
        "KLIC": 0.3,
        "MSTR": 0.7,
        "POWL": 0.4,
        "SMCI": 0.8,
        "UFPT": 0.3,
    },
    "EFA": {
        "ASML": 2.2,
        "AZN": 1.1,
        "MC": 1.9,
        "NVO": 2.8,
        "Nestle": 1.0,
        "ROCHE": 0.9,
        "SAP": 1.5,
        "SHEL": 1.9,
        "TMO": 0.8,
    },
    "EEM": {
        "BABA": 2.6,
        "HDFCBANK": 0.6,
        "ICBC": 1.0,
        "PDD": 1.1,
        "PETROBRAS": 0.7,
        "RELIANCE": 1.6,
        "SAMSUNG": 1.4,
        "TCEHY": 2.3,
        "TSM": 5.5,
        "VALE": 0.8,
    },
    "AGG": {
        "CORP": 2.6,
        "MBS": 6.2,
        "UST": 14.3,
    },
    "GLD": {
        "GLD": 100.0,
    },
    "XLK": {
        "AAPL": 22.5,
        "ACN": 1.2,
        "ADBE": 2.1,
        "AMD": 3.2,
        "AVGO": 5.5,
        "CRM": 2.8,
        "CSCO": 1.8,
        "MSFT": 21.8,
        "NVDA": 18.2,
        "ORCL": 1.5,
    },
}


def frac(holdings):
    """The same sleeve as fractions instead of percent."""
    return {t: w / 100.0 for t, w in holdings.items()}


# (case name, [(portfolio name, holdings), ...])
CASES = [
    ("etf-subset-8", [(t, UNIVERSE[t]) for t in
                      ("SPY", "QQQ", "IWM", "EFA", "EEM", "AGG", "GLD", "XLK")]),
    ("etf-subset-4-cross-asset", [(t, UNIVERSE[t]) for t in
                                  ("IWM", "EFA", "EEM", "AGG")]),
    ("identical-pair", [("SPY", UNIVERSE["SPY"]), ("SPY-again", UNIVERSE["SPY"])]),
    ("single-portfolio", [("GLD", UNIVERSE["GLD"])]),
    ("unit-invariance-percent-vs-fraction",
     [("SPY-percent", UNIVERSE["SPY"]), ("SPY-fraction", frac(UNIVERSE["SPY"]))]),
]


def jaccard(a, b):
    """Set Jaccard; two empty sets are identical (1.0)."""
    a, b = set(a), set(b)
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def weighted_overlap(a, b):
    """Sum of min(wa, wb) over shared tickers (raw, no rescaling)."""
    return sum(min(w, b[t]) for t, w in a.items() if t in b)


def normalize(holdings):
    total = sum(holdings.values())
    return {t: w / total for t, w in holdings.items()}


def matrix(portfolios, score):
    """Symmetric matrix with an exact unit diagonal, like the Rust API."""
    n = len(portfolios)
    m = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            v = score(portfolios[i], portfolios[j])
            m[i][j] = m[j][i] = v
    return m


def build():
    cases = []
    for name, entries in CASES:
        holdings = [h for _, h in entries]
        norm = [normalize(h) for h in holdings]
        cases.append({
            "name": name,
            "input": {
                "portfolios": [
                    {"name": n, "holdings": h} for n, h in entries
                ]
            },
            "expected": {
                "jaccard": matrix(holdings, jaccard),
                "weighted": matrix(norm, weighted_overlap),
            },
        })
    return {
        "fmt": "estate.data",
        "ver": 1,
        "kind": "quant.fixture.v1",
        "updated_at": "2026-12-15T00:00:00Z",
        "data": {
            "name": "overlap-matrix",
            "reference": {
                "implementation": "python",
                "version": f"{platform.python_version()} (stdlib-only overlap reference)",
            },
            "tolerance": {"atol": 1e-12, "rtol": 1e-12},
            "cases": cases,
        },
    }


def main():
    envelope = build()
    if "--write" in sys.argv:
        FIXTURE.write_text(json.dumps(envelope, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {FIXTURE}")
    else:
        print(json.dumps(envelope, indent=2))


if __name__ == "__main__":
    main()
