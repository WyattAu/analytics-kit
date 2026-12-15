#!/usr/bin/env python3
"""Independent reference for the efficient-frontier fixture (A-10).

Pure Python, standard library only: Gaussian elimination with partial
pivoting and the Merton closed form are re-implemented here from the
published formulas and share no code with the Rust implementation, so
the fixture is a differential test (NUMERIC-STANDARD NS-27).

Formulas (Markowitz, "Portfolio Selection", Journal of Finance 7(1),
1952; Merton, "An Analytic Derivation of the Efficient Portfolio
Frontier", JFQA 7(4), 1972), with x1 = Sigma^-1 1 and x2 = Sigma^-1 mu:

    A = 1'x1, B = 1'x2, C = mu'x2, D = A C - B^2
    w(m) = ((C - m B)/D) x1 + ((m A - B)/D) x2      frontier weights
    var(m) = (C - 2 m B + m^2 A)/D                   along the frontier
    m0 = B/A                                        minimum-variance return
    z = Sigma^-1 (mu - rf 1)
    w_tan = z / sum(z),  SR_max = sqrt((mu - rf)' z)

Sigma is never inverted: every use is a solve of Sigma x = b.

Tolerance (NS-20/NS-21): f64 inputs and 1-3 asset systems, so the
accumulated error is many orders below atol = rtol = 1e-12; a wrong
formula diverges at the O(1e-3) level, which that bound still
discriminates (NS-24).

Usage:
    python3 examples/frontier_reference.py            # print the envelope
    python3 examples/frontier_reference.py --write    # write the fixture
"""

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIXTURE = ROOT / "tests" / "fixtures" / "frontier.json"

SOURCE = (
    "Markowitz 1952 (JF 7(1)); Merton 1972 (JFQA 7(4)); "
    "SPY/QQQ/AGG window from the A-10 dataset"
)

# Same real SPY/QQQ/AGG daily window as the original A-10 fixture, plus
# synthetic 2-asset and 1-asset cases for the analytic checks.
SPY_QQQ_AGG_MU = [
    0.0004053607860386115,
    0.0005076707430714496,
    -0.00013184449215372283,
]
SPY_QQQ_AGG_COV = [
    [0.0001221671168586576, 0.00015697895668124957, 9.183752153328758e-06],
    [0.00015697895668124957, 0.00022368795500711414, 1.0961473337404942e-05],
    [9.183752153328758e-06, 1.0961473337404942e-05, 1.5317252446508738e-05],
]
RF_DAILY = 0.00015873015873015873

# (name, mu, cov, n_points, rf)
CASES = [
    ("spy-qqq-agg-5-points", SPY_QQQ_AGG_MU, SPY_QQQ_AGG_COV, 5, RF_DAILY),
    (
        "two-asset-analytic",
        [0.10, 0.20],
        [[0.04, 0.02], [0.02, 0.09]],
        4,
        0.03,
    ),
    ("single-asset-3-points", [0.01], [[0.04]], 3, 0.002),
    ("three-asset-1-point", [0.05, 0.08, 0.03],
     [[0.02, 0.006, 0.004], [0.006, 0.05, 0.01], [0.004, 0.01, 0.03]], 1, 0.01),
    ("three-asset-0-points", [0.05, 0.08, 0.03],
     [[0.02, 0.006, 0.004], [0.006, 0.05, 0.01], [0.004, 0.01, 0.03]], 0, 0.01),
]


def solve(a, b):
    """Solve A x = b by Gaussian elimination with partial pivoting."""
    n = len(b)
    m = [row[:] for row in a]
    x = b[:]
    for k in range(n):
        piv = max(range(k, n), key=lambda r: abs(m[r][k]))
        if abs(m[piv][k]) < 1e-14:
            raise ValueError("singular")
        m[k], m[piv] = m[piv], m[k]
        x[k], x[piv] = x[piv], x[k]
        pv = m[k][k]
        for r in range(k + 1, n):
            f = m[r][k] / pv
            if f:
                for c in range(k, n):
                    m[r][c] -= f * m[k][c]
                x[r] -= f * x[k]
    out = [0.0] * n
    for r in range(n - 1, -1, -1):
        out[r] = (x[r] - sum(m[r][c] * out[c] for c in range(r + 1, n))) / m[r][r]
    return out


def dot(u, v):
    return sum(a * b for a, b in zip(u, v))


def frontier_points(mu, cov, n_points):
    n = len(mu)
    ones = [1.0] * n
    x1 = solve(cov, ones)
    x2 = solve(cov, mu)
    a = sum(x1)
    b = dot(mu, x1)
    c = dot(mu, x2)
    d = a * c - b * b
    if n_points == 0:
        return []
    if n == 1:
        # One asset: the only portfolio is the asset; D = 0 by
        # construction because mu is trivially proportional to 1.
        return [[math.sqrt(max(cov[0][0], 0.0)), mu[0]] for _ in range(n_points)]
    if a <= 0 or abs(d) < 1e-14:
        raise ValueError("degenerate")
    lo = b / a
    hi = max(max(mu), lo)
    out = []
    for i in range(n_points):
        if n_points == 1:
            m = lo
        else:
            m = lo + (i / (n_points - 1)) * (hi - lo)
        w = [((c - m * b) / d) * o + ((m * a - b) / d) * q for o, q in zip(x1, x2)]
        ret = dot(w, mu)
        var = dot(w, [sum(cov[j][k] * w[k] for k in range(n)) for j in range(n)])
        out.append([math.sqrt(max(var, 0.0)), ret])
    return out


def tangency(mu, cov, rf):
    excess = [m - rf for m in mu]
    z = solve(cov, excess)
    total = sum(z)
    if abs(total) < 1e-14:
        raise ValueError("degenerate tangency direction")
    return [v / total for v in z], math.sqrt(max(dot(excess, z), 0.0))


def envelope():
    cases = []
    for name, mu, cov, n_points, rf in CASES:
        w, sr = tangency(mu, cov, rf)
        cases.append(
            {
                "name": name,
                "input": {"mu": mu, "cov": cov, "n_points": n_points, "rf": rf},
                "expected": {
                    "points": frontier_points(mu, cov, n_points),
                    "tangency_weights": w,
                    "max_sharpe": sr,
                },
            }
        )
    return {
        "fmt": "estate.data",
        "ver": 1,
        "kind": "quant.fixture.v1",
        "data": {
            "name": "efficient-frontier-merton",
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
