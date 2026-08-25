use evalflow::metrics::{Contains, CustomAsyncMetric, ExactMatch, F1Score};
use evalflow::{MetricResult, TestCase, TestSuite};

#[tokio::test]
async fn case_report_uses_the_id_the_test_case_was_given() {
    let suite = TestSuite::new()
        .case(TestCase::new("q", "Paris").id("capital-fr").expected("Paris"))
        .metric(ExactMatch);

    let report = suite.run().await;
    assert_eq!(report.cases[0].id, "capital-fr");
}

#[tokio::test]
async fn case_report_falls_back_to_a_positional_id_when_unset() {
    let suite = TestSuite::new()
        .case(TestCase::new("q1", "Paris").expected("Paris"))
        .case(TestCase::new("q2", "Paris").id("capital-fr").expected("Paris"))
        .case(TestCase::new("q3", "Paris").expected("Paris"))
        .metric(ExactMatch);

    let report = suite.run().await;
    assert_eq!(report.cases[0].id, "case-0");
    assert_eq!(report.cases[1].id, "capital-fr");
    assert_eq!(report.cases[2].id, "case-2");
}

#[tokio::test]
async fn exact_match_scores_one_only_on_exact_equality() {
    let suite = TestSuite::new()
        .case(TestCase::new("q", "Paris").expected("Paris"))
        .case(TestCase::new("q", "paris").expected("Paris"))
        .metric(ExactMatch);

    let report = suite.run().await;
    assert_eq!(report.cases[0].metric_results[0].score, 1.0);
    assert_eq!(report.cases[1].metric_results[0].score, 0.0);
    assert_eq!(report.pass_rate, 0.5);
}

#[tokio::test]
async fn contains_checks_substring_not_equality() {
    let suite = TestSuite::new()
        .case(TestCase::new("q", "The capital is Paris, France").expected("Paris"))
        .metric(Contains);

    let report = suite.run().await;
    assert!(report.cases[0].passed);
}

#[tokio::test]
async fn f1_score_gives_partial_credit_for_partial_overlap() {
    let suite = TestSuite::new()
        .case(TestCase::new("q", "the quick brown fox").expected("the quick brown dog"))
        .metric(F1Score::default());

    let report = suite.run().await;
    let score = report.cases[0].metric_results[0].score;
    assert!(
        score > 0.0 && score < 1.0,
        "expected partial credit, got {score}"
    );
}

#[tokio::test]
async fn f1_score_with_no_expected_output_scores_zero() {
    let suite = TestSuite::new()
        .case(TestCase::new("q", "anything"))
        .metric(F1Score::default());

    let report = suite.run().await;
    assert_eq!(report.cases[0].metric_results[0].score, 0.0);
}

#[tokio::test]
async fn average_scores_are_computed_per_metric_across_cases() {
    let suite = TestSuite::new()
        .case(TestCase::new("q1", "yes").expected("yes"))
        .case(TestCase::new("q2", "no").expected("yes"))
        .metric(ExactMatch);

    let report = suite.run().await;
    assert_eq!(report.average_scores["exact_match"], 0.5);
}

#[tokio::test]
async fn custom_async_metric_can_use_context_and_explain_its_score() {
    let suite = TestSuite::new()
        .case(
            TestCase::new(
                "What's our refund policy?",
                "We offer guaranteed refunds any time.",
            )
            .context(["Refunds are only available within 30 days of purchase."]),
        )
        .async_metric(CustomAsyncMetric::new("faithfulness", |case| async move {
            let grounded = case
                .context
                .iter()
                .any(|c| case.actual_output.contains("30 days") && c.contains("30 days"));
            if grounded {
                MetricResult::new("faithfulness", 1.0, 0.7)
            } else {
                MetricResult::new("faithfulness", 0.1, 0.7)
                    .with_reason("claims a guarantee not present in the retrieved context")
            }
        }));

    let report = suite.run().await;
    assert!(!report.cases[0].passed);
    assert_eq!(
        report.cases[0].metric_results[0].reason.as_deref(),
        Some("claims a guarantee not present in the retrieved context")
    );
}

#[tokio::test]
async fn sync_and_async_metrics_can_run_in_the_same_suite() {
    let suite = TestSuite::new()
        .case(TestCase::new("q", "42").expected("42"))
        .metric(ExactMatch)
        .async_metric(CustomAsyncMetric::new("always_passes", |_case| async {
            MetricResult::new("always_passes", 1.0, 0.5)
        }));

    let report = suite.run().await;
    assert_eq!(report.cases[0].metric_results.len(), 2);
    assert!(report.cases[0].passed);
}
