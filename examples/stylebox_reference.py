#!/usr/bin/env python3
"""Independent reference for the style-box loadings fixture (A-07).

Pure Python, standard library only: the threshold classifier is
re-implemented here from the documented rules (NUMERIC-STANDARD NS-23
boundary rejection, inclusive-outward threshold ties) and shares no code
with the Rust implementation, so the fixture is a differential test
(NS-27).

Usage:
    python3 examples/stylebox_reference.py            # print the envelope
    python3 examples/stylebox_reference.py --write    # write the fixture
"""

import json
import math
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIXTURE = ROOT / "tests" / "fixtures" / "style-box-loadings.json"

# The documented default threshold (src/stylebox.rs DEFAULT_THRESHOLD).
THRESHOLD = 0.25

# (name, market, size, value): every cell, both threshold boundaries,
# just-inside, zero, negative market, subnormal and extreme magnitudes,
# and negative zero.
CASES = [
    ("small-value", 1.0, 0.8, 0.6),
    ("small-blend", 1.0, 0.8, 0.0),
    ("small-growth", 1.0, 0.8, -0.6),
    ("mid-value", 1.0, 0.0, 0.6),
    ("mid-blend-zero-vector", 1.0, 0.0, 0.0),
    ("mid-growth", 1.0, 0.0, -0.6),
    ("large-value", 1.0, -0.8, 0.6),
    ("large-blend", 1.0, -0.8, 0.0),
    ("large-growth", 1.0, -0.8, -0.6),
    ("boundary-high-inclusive", 0.9, 0.25, 0.25),
    ("boundary-low-inclusive", 0.9, -0.25, -0.25),
    ("just-inside-centre", 1.1, 0.2499999, -0.2499999),
    ("negative-market", -0.5, 0.3, -0.3),
    ("leveraged-market", 2.5, -0.4, 0.7),
    ("subnormal", 1e-300, 1e-300, -1e-300),
    ("extreme", 1e300, 4e299, -4e299),
    ("zero-market", 0.0, 0.5, -0.5),
    ("negative-zero", -0.0, -0.0, -0.0),
]


def classify(market, size, value):
    """The documented placement: reject non-finite, then ±threshold bands."""
    for x in (market, size, value):
        if math.isnan(x) or math.isinf(x):
            raise ValueError(f"non-finite loading: {x}")
    if size >= THRESHOLD:
        size_bucket = "small"
    elif size <= -THRESHOLD:
        size_bucket = "large"
    else:
        size_bucket = "mid"
    if value >= THRESHOLD:
        style_bucket = "value"
    elif value <= -THRESHOLD:
        style_bucket = "growth"
    else:
        style_bucket = "blend"
    return {
        "size": size_bucket,
        "style": style_bucket,
        "size_score": size,
        "value_score": value,
    }


def build():
    return {
        "fmt": "estate.data",
        "ver": 1,
        "kind": "quant.fixture.v1",
        "updated_at": "2026-12-14T00:00:00Z",
        "data": {
            "name": "style-box-loadings",
            "reference": {
                "implementation": "python",
                "version": f"{platform.python_version()} (stdlib-only threshold classifier)",
            },
            "tolerance": {"atol": 1e-12, "rtol": 1e-12},
            "cases": [
                {
                    "name": name,
                    "input": {"market": market, "size": size, "value": value},
                    "expected": classify(market, size, value),
                }
                for name, market, size, value in CASES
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
