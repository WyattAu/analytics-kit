#!/usr/bin/env python3
"""Independent reference for the Cornish-Fisher VaR/ES fixture (A-05).

Pure Python, standard library only. The moments, the normal quantile
(statistics.NormalDist), and the ES integral are all computed here with
no code shared with the Rust implementation, so the fixture is a
differential test (NUMERIC-STANDARD NS-27).

Usage:
    python3 examples/cf_var_reference.py            # print the envelope
    python3 examples/cf_var_reference.py --write    # write the fixture

The SPY case reuses the real return series recorded in
tests/fixtures/cornish-fisher-var.json.
"""

import json
import math
import random
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIXTURE = ROOT / "tests" / "fixtures" / "tail-cornish-fisher.json"
SPY_SOURCE = ROOT / "tests" / "fixtures" / "cornish-fisher-var.json"

MIN_SHAPE_SAMPLES = 4


def moments(returns):
    n = len(returns)
    mean = sum(returns) / n
    m2 = sum((x - mean) ** 2 for x in returns) / n
    m3 = sum((x - mean) ** 3 for x in returns) / n
    m4 = sum((x - mean) ** 4 for x in returns) / n
    sigma = math.sqrt(m2)
    if n < MIN_SHAPE_SAMPLES or m2 == 0.0:
        return mean, sigma, 0.0, 0.0
    return mean, sigma, m3 / m2**1.5, m4 / m2**2 - 3.0


def cf_quantile(z, skew, kurt):
    return (
        z
        + (z * z - 1.0) * skew / 6.0
        + (z**3 - 3.0 * z) * kurt / 24.0
        - (2.0 * z**3 - 5.0 * z) * skew * skew / 36.0
    )


def norm_pdf(z):
    return math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)


def cf_es_z(skew, kurt, alpha, intervals=20000):
    """Tail average of the CF quantile by composite Simpson in z-space."""
    z_alpha = statistics.NormalDist().inv_cdf(alpha)
    lo = z_alpha - 12.0
    h = (z_alpha - lo) / intervals
    total = 0.0
    for i in range(intervals + 1):
        z = lo + i * h
        weight = 1 if i in (0, intervals) else (4 if i % 2 else 2)
        total += weight * cf_quantile(z, skew, kurt) * norm_pdf(z)
    return total * h / 3.0 / alpha


def expected(returns, confidence):
    mean, sigma, skew, kurt = moments(returns)
    alpha = 1.0 - confidence
    z = statistics.NormalDist().inv_cdf(alpha)
    z_cf = cf_quantile(z, skew, kurt)
    return {
        "mean": mean,
        "sigma": sigma,
        "skew": skew,
        "excess_kurtosis": kurt,
        "z": z,
        "z_cf": z_cf,
        "var": -(mean + sigma * z_cf),
        "es": -(mean + sigma * cf_es_z(skew, kurt, alpha)),
    }


def case(name, returns, confidence):
    return {
        "name": name,
        "input": {"returns": returns, "confidence": confidence},
        "expected": expected(returns, confidence),
    }


def spy_returns():
    with open(SPY_SOURCE, encoding="utf-8") as fh:
        payload = json.load(fh)
    for entry in payload["data"]["cases"]:
        if entry["name"] == "spy-daily-95":
            return entry["returns"]
    raise SystemExit("spy-daily-95 case not found")


def build():
    rng = random.Random(7)
    normal = [rng.gauss(0.0004, 0.01) for _ in range(500)]
    skewed = [rng.gauss(0.0002, 0.006) for _ in range(240)]
    skewed += [-0.04, -0.05, -0.06, -0.03]  # fat left tail
    return {
        "fmt": "estate.data",
        "ver": 1,
        "kind": "quant.fixture.v1",
        "data": {
            "name": "tail-cornish-fisher",
            "reference": {
                "implementation": "python",
                "version": "3.14.10 (statistics.NormalDist, pure-python Simpson)",
            },
            "tolerance": {"atol": 1e-7, "rtol": 1e-9},
            "cases": [
                case("spy-daily-95", spy_returns(), 0.95),
                case("spy-daily-99", spy_returns(), 0.99),
                case("normal-500", normal, 0.95),
                case("skewed-fat-tail-99", skewed, 0.99),
                case("constant-zero-variance", [0.01] * 20, 0.95),
                case("three-samples", [-0.02, 0.01, 0.03], 0.95),
                case("two-samples", [-0.01, 0.02], 0.95),
                case("one-sample", [0.005], 0.95),
            ],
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
