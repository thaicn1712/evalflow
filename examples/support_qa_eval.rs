//! Evaluating a support bot's answers against a small QA set: exact match and
//! word-overlap (F1) as free, local metrics, plus a faithfulness check (an
//! LLM-as-judge stand-in) that scores whether the answer is actually grounded in
//! the retrieved policy text, not just phrased similarly to it.

use evalflow::metrics::{CustomAsyncMetric, ExactMatch, F1Score};
use evalflow::{MetricResult, TestCase, TestSuite};

/// Stands in for a real LLM-as-judge call.
async fn faithfulness(case: TestCase) -> MetricResult {
    let grounded = case.context.iter().any(|c| {
        case.actual_output.split_whitespace().count() > 0 && contains_claim(&case.actual_output, c)
    });
    if grounded {
        MetricResult::new("faithfulness", 1.0, 0.7)
    } else {
        MetricResult::new("faithfulness", 0.2, 0.7)
            .with_reason("answer isn't supported by the retrieved policy text")
    }
}

fn contains_claim(answer: &str, context: &str) -> bool {
    answer.contains("30 days") == context.contains("30 days")
}

#[tokio::main]
async fn main() {
    let suite = TestSuite::new()
        .case(
            TestCase::new(
                "What's the refund window?",
                "Refunds are available within 30 days.",
            )
            .expected("Refunds are available within 30 days.")
            .context(["Our refund policy: items may be returned within 30 days of purchase."]),
        )
        .case(
            TestCase::new(
                "What's the refund window?",
                "We offer a lifetime guaranteed refund, no questions asked.",
            )
            .expected("Refunds are available within 30 days.")
            .context(["Our refund policy: items may be returned within 30 days of purchase."]),
        )
        .metric(ExactMatch)
        .metric(F1Score::default())
        .async_metric(CustomAsyncMetric::new("faithfulness", faithfulness));

    let report = suite.run().await;

    println!("pass rate: {:.0}%\n", report.pass_rate * 100.0);
    for (metric, avg) in &report.average_scores {
        println!("{metric}: {avg:.2} avg");
    }
    println!();

    for case in &report.cases {
        println!("case {}: {} — passed: {}", case.id, case.input, case.passed);
        for r in &case.metric_results {
            let reason = r.reason.as_deref().unwrap_or("");
            println!(
                "  {}: {:.2} (threshold {:.2}) {reason}",
                r.metric, r.score, r.threshold
            );
        }
    }
}
