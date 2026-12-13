# analytics-kit

Portfolio analytics math core for the WyattAu quant stack:
**drawdown** (max drawdown, underwater series, recovery index) and
**HHI concentration** (basis-point weights, DOJ thresholds) today —
the factor regression / frontier / attribution set lands as the
[quant workshop](https://github.com/WyattAu/engineering-standards)
proceeds (packages A-03..A-12).

Every function is **golden-fixture validated** (the N-02 pattern:
reference values from an independent implementation, compared exactly
or within documented tolerance) and property-test covered where the
math admits it. The `json` feature exposes `fixtures`, the N-02
harness: record reference outputs, replay them, and report conformance
percent with the numeric standard's tolerance policy.

`#![no_std]` + `alloc` core. Returns/ratios are f64 (documented
tolerance); weights are basis points in i64 (integer, exact) per the
estate numeric standard.
