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
and the built-in widgets - drawdown (`{"prices": [...]}` in, max
drawdown / trough / recovery / underwater out), HHI concentration
(`{"weights": [...]}` plus optional sectors in, HHI / sector HHI / DOJ
band out), rolling beta (`{"asset", "benchmark", "window"}` in, beta /
tracking error / information ratio out), momentum rotation, factor
regression, tail VaR (`{"returns", "confidence"}` in, the
Cornish-Fisher surface out), the omega surface (`{"returns",
"thresholds"}` in, `[threshold, omega]` pairs out), the style box
(`{"loadings": {market, size, value}}` in, cell / axes / label out),
historical stress replay (`{"weights": {asset: exposure}, "scenario"}`
in, portfolio shock / contributions / severity out), Brinson
attribution (four aligned weight and return arrays in, allocation /
selection / interaction out), the efficient frontier (`{"mu",
"cov", "n_points"}` in, `[risk, return]` points out), the tangency
portfolio, frontier weights at target returns, raw-shock stress replay,
holdings overlap matrices, the momentum signal series, relative style
cells (`{"loadings": [[size, value], ...]}` in, tercile cells / labels
out), the probit surface (`{"p": [...]}` in, normal quantiles out),
historical VaR (`{"returns", "confidence"}` in, the empirical loss
quantile out), and the per-asset rolling-beta heatmap (`{"assets",
"benchmark", "window"}` in, one beta row per asset out) - each with a
recorded golden fixture replayed at 100% conformance.

The `json` feature also exposes `study`, the WS-G research pipeline:
given an aligned daily close panel it computes the deterministic numbers
behind a study bundle (equal-weight portfolio drawdown, per-ETF drawdown
distribution, cross-sectional HHI, rolling market beta, historical VaR,
Fama-French regression) and compares result trees under the numeric
standard's tolerance. The first study, with its `quant.study.v1`
manifest and reproducibility test, lives in `docs/studies/`.

`#![no_std]` + `alloc` core. Returns/ratios are f64 (documented
tolerance); weights are basis points in i64 (integer, exact) per the
estate numeric standard.
