# evalflow

[![crates.io](https://img.shields.io/crates/v/evalflow.svg?style=flat)](https://crates.io/crates/evalflow)
[![docs.rs](https://docs.rs/evalflow/badge.svg?style=flat)](https://docs.rs/evalflow)
[![CI](https://github.com/thaicn1712/evalflow/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/thaicn1712/evalflow/actions/workflows/ci.yml)
[![license](https://img.shields.io/crates/l/evalflow.svg?style=flat)](LICENSE)

DeepEval-style graded-score test suites for LLM output, in Rust. No Rust equivalent to DeepEval/RAGAS exists as of 2026 — this covers the "score it, don't just pass/fail it" half; see [`guardflow`](https://crates.io/crates/guardflow) for the "block bad output in production" half.

## Install

```bash
cargo add evalflow
```

## Usage

```rust,ignore
use evalflow::{TestCase, TestSuite};
use evalflow::metrics::{F1Score, ExactMatch};

let suite = TestSuite::new()
    .case(TestCase::new("capital of France?", "Paris").id("capital-fr").expected("Paris"))
    .case(TestCase::new("capital of Japan?", "I think it's Tokyo").expected("Tokyo"))
    .metric(ExactMatch)
    .metric(F1Score::default());

let report = suite.run().await;
println!("pass rate: {:.0}%", report.pass_rate * 100.0);
for (metric, avg) in &report.average_scores {
    println!("{metric}: {avg:.2} avg");
}
```

`TestCase::id` is optional — set it when you need a stable identifier to key results by (e.g. for interop with formats like [EvalPort](https://github.com/adhabnr-ux/evalport)'s `ResultSet`, which requires one). `CaseReport::id` in the report always carries a value: the id you gave the case, or a positional fallback (`case-0`, `case-1`, ...) if you didn't set one.

## Metrics

`ExactMatch`, `Contains`, `F1Score` (word-overlap, SQuAD-style — a real graded score with no network call). For anything semantic — answer relevancy, RAG faithfulness/groundedness against `TestCase::context`, toxicity — `CustomAsyncMetric` wraps an async closure as an LLM-as-judge check; `evalflow` doesn't assume a provider.

## Examples

```bash
cargo run --example support_qa_eval   # sync metrics + an async faithfulness check, full report
```

## Benchmarks

`cargo bench` ([`benches/overhead.rs`](benches/overhead.rs)):

| Scenario | Time |
|---|---|
| `TestSuite::run`, 100 cases, 2 sync metrics | ~69 µs |

## License

MIT
