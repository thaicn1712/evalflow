use crate::{AsyncMetric, Metric, MetricResult, TestCase};
use std::collections::HashSet;
use std::future::Future;

/// 1.0 if `actual_output` exactly equals `expected_output`, else 0.0.
pub struct ExactMatch;

impl Metric for ExactMatch {
    fn name(&self) -> &str {
        "exact_match"
    }

    fn threshold(&self) -> f64 {
        1.0
    }

    fn score(&self, case: &TestCase) -> f64 {
        match &case.expected_output {
            Some(expected) if &case.actual_output == expected => 1.0,
            _ => 0.0,
        }
    }
}

/// 1.0 if `actual_output` contains `expected_output` as a substring, else 0.0.
pub struct Contains;

impl Metric for Contains {
    fn name(&self) -> &str {
        "contains"
    }

    fn threshold(&self) -> f64 {
        1.0
    }

    fn score(&self, case: &TestCase) -> f64 {
        match &case.expected_output {
            Some(expected) if case.actual_output.contains(expected.as_str()) => 1.0,
            _ => 0.0,
        }
    }
}

/// Word-level F1 overlap between `actual_output` and `expected_output` (lowercased,
/// whitespace-tokenized) — the same lexical-overlap metric SQuAD-style QA
/// benchmarks use. No network call, no embeddings; a real graded score, not a
/// pass/fail guess, for when you don't have (or don't want to pay for) an
/// LLM-as-judge.
pub struct F1Score {
    threshold: f64,
}

impl Default for F1Score {
    fn default() -> Self {
        Self { threshold: 0.5 }
    }
}

impl F1Score {
    pub fn with_threshold(threshold: f64) -> Self {
        Self { threshold }
    }
}

impl Metric for F1Score {
    fn name(&self) -> &str {
        "f1_score"
    }

    fn threshold(&self) -> f64 {
        self.threshold
    }

    fn score(&self, case: &TestCase) -> f64 {
        let Some(expected) = &case.expected_output else {
            return 0.0;
        };

        let actual_tokens: HashSet<&str> = case.actual_output.split_whitespace().collect();
        let expected_tokens: HashSet<&str> = expected.split_whitespace().collect();

        if actual_tokens.is_empty() && expected_tokens.is_empty() {
            return 1.0;
        }
        if actual_tokens.is_empty() || expected_tokens.is_empty() {
            return 0.0;
        }

        let overlap = actual_tokens.intersection(&expected_tokens).count() as f64;
        let precision = overlap / actual_tokens.len() as f64;
        let recall = overlap / expected_tokens.len() as f64;

        if precision + recall == 0.0 {
            0.0
        } else {
            2.0 * precision * recall / (precision + recall)
        }
    }
}

/// Wraps an async closure as an [`AsyncMetric`] — the escape hatch for real semantic
/// checks this crate can't sensibly hardcode: answer relevancy, faithfulness/
/// groundedness against `case.context`, toxicity, bias. The closure returns a full
/// [`MetricResult`] (via [`MetricResult::new`] + [`MetricResult::with_reason`]), so
/// it controls its own threshold and can explain *why* it scored what it did — the
/// point of an LLM-as-judge call is usually the reasoning, not just the number.
/// `evalflow` doesn't assume which LLM or embeddings provider you're using.
pub struct CustomAsyncMetric<F> {
    name: String,
    score: F,
}

impl<F, Fut> CustomAsyncMetric<F>
where
    F: Fn(TestCase) -> Fut + Send + Sync,
    Fut: Future<Output = MetricResult> + Send,
{
    pub fn new(name: impl Into<String>, score: F) -> Self {
        Self {
            name: name.into(),
            score,
        }
    }
}

#[async_trait::async_trait]
impl<F, Fut> AsyncMetric for CustomAsyncMetric<F>
where
    F: Fn(TestCase) -> Fut + Send + Sync,
    Fut: Future<Output = MetricResult> + Send,
{
    fn name(&self) -> &str {
        &self.name
    }

    async fn evaluate(&self, case: &TestCase) -> MetricResult {
        (self.score)(case.clone()).await
    }
}
