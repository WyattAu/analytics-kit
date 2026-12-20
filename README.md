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

The `json` feature also exposes `widget`, the WS-D widget factory: a
`Widget` contract (`name`, `compute` over JSON input/output), a
duplicate-rejecting `WidgetRegistry` with deterministic serialization,
and twelve built-in widgets, each with a recorded golden fixture
replayed at 100% conformance: drawdown (max drawdown / trough /
recovery / underwater), HHI concentration (HHI / sector HHI / DOJ
band), rolling beta (beta / tracking error / information ratio),
momentum rotation ranking, Fama-French factor regression, holdings
overlap (Jaccard and weighted matrices), mean-variance frontier
points, historical scenario stress replay, Brinson-Fachler
attribution, the 3x3 style box, the omega-ratio surface, and
Cornish-Fisher VaR. The registry expands toward the quant workshop's
20-widget target as the remaining packages land.

`#![no_std]` + `alloc` core. Returns/ratios are f64 (documented
tolerance); weights are basis points in i64 (integer, exact) per the
estate numeric standard.
