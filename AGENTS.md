# AGENTS.md — analytics-kit

Portfolio analytics math core (WS-C of the quant workshop).

## Hard rules

1. **Golden fixtures are the acceptance gate**: every public function
   carries a fixture file (tests/fixtures/*.json, estate.data
   quant.fixture.v1) whose expected values come from an INDEPENDENT
   reference implementation (python). A function without fixtures is
   not done.
2. **Weights are i64 basis points** (sum to 10000, validated).
   Ratios/returns are f64 with documented tolerance.
3. New math = new module + new fixtures + bench when hot-looped.
   Property tests for anything overflow-prone.
4. CI is the shared rust-kit workflow, tier a.

## Known traps

- Minified HTML strips attribute quotes (sweep regexes must accept
  both) — irrelevant here but recorded as the session lesson that
  produced this crate.
