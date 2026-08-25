#![doc = include_str!("../README.md")]

use std::collections::HashMap;

pub mod metrics;

/// One thing to evaluate: an input, the actual output for it, and optionally what
/// the output should have been (`expected_output`) and what it should be grounded
/// in (`context`, for RAG-style faithfulness checks).
#[derive(Debug, Clone, Default)]
pub struct TestCase {
    pub id: Option<String>,
    pub input: String,
    pub actual_output: String,
    pub expected_output: Option<String>,
    pub context: Vec<String>,
}

impl TestCase {
    pub fn new(input: impl Into<String>, actual_output: impl Into<String>) -> Self {
        Self {
            id: None,
            input: input.into(),
            actual_output: actual_output.into(),
            expected_output: None,
            context: Vec::new(),
        }
    }

    /// A stable identifier for this case, for interop with formats (e.g. EvalPort's
    /// `ResultSet`) that key results by test case id rather than position.
    pub fn id(mut self, id: impl Into<String>) -> Self {
        self.id = Some(id.into());
        self
    }

    pub fn expected(mut self, expected_output: impl Into<String>) -> Self {
        self.expected_output = Some(expected_output.into());
        self
    }

    pub fn context(mut self, context: impl IntoIterator<Item = impl Into<String>>) -> Self {
        self.context = context.into_iter().map(Into::into).collect();
        self
    }
}

/// The result of scoring one [`TestCase`] against one metric.
#[derive(Debug, Clone, PartialEq)]
pub struct MetricResult {
    pub metric: String,
    pub score: f64,
    pub threshold: f64,
    pub passed: bool,
    pub reason: Option<String>,
}

impl MetricResult {
    pub fn new(metric: impl Into<String>, score: f64, threshold: f64) -> Self {
        Self {
            metric: metric.into(),
            score,
            passed: score >= threshold,
            threshold,
            reason: None,
        }
    }

    pub fn with_reason(mut self, reason: impl Into<String>) -> Self {
        self.reason = Some(reason.into());
        self
    }
}

/// A graded (0.0-1.0) sync scoring check — cheap, local, no network call.
pub trait Metric: Send + Sync {
    fn name(&self) -> &str;
    /// Score in `0.0..=1.0`; higher is better.
    fn score(&self, case: &TestCase) -> f64;
    /// Minimum score to count as passing. Default `0.5`.
    fn threshold(&self) -> f64 {
        0.5
    }

    fn evaluate(&self, case: &TestCase) -> MetricResult {
        MetricResult::new(self.name(), self.score(case), self.threshold())
    }
}

/// A graded scoring check that needs a network call — an LLM-as-judge for
/// faithfulness/relevancy/toxicity, an embeddings API for semantic similarity.
#[async_trait::async_trait]
pub trait AsyncMetric: Send + Sync {
    fn name(&self) -> &str;
    async fn evaluate(&self, case: &TestCase) -> MetricResult;
}

/// A set of [`TestCase`]s scored against a set of [`Metric`]s/[`AsyncMetric`]s.
#[derive(Default)]
pub struct TestSuite {
    cases: Vec<TestCase>,
    metrics: Vec<Box<dyn Metric>>,
    async_metrics: Vec<Box<dyn AsyncMetric>>,
}

impl TestSuite {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn case(mut self, case: TestCase) -> Self {
        self.cases.push(case);
        self
    }

    pub fn metric(mut self, metric: impl Metric + 'static) -> Self {
        self.metrics.push(Box::new(metric));
        self
    }

    pub fn async_metric(mut self, metric: impl AsyncMetric + 'static) -> Self {
        self.async_metrics.push(Box::new(metric));
        self
    }

    /// Score every case against every metric and aggregate the results.
    pub async fn run(&self) -> EvalReport {
        let mut case_reports = Vec::with_capacity(self.cases.len());

        for (index, case) in self.cases.iter().enumerate() {
            let mut results: Vec<MetricResult> =
                self.metrics.iter().map(|m| m.evaluate(case)).collect();
            for m in &self.async_metrics {
                results.push(m.evaluate(case).await);
            }
            let passed = results.iter().all(|r| r.passed);
            case_reports.push(CaseReport {
                id: case.id.clone().unwrap_or_else(|| format!("case-{index}")),
                input: case.input.clone(),
                metric_results: results,
                passed,
            });
        }

        let total = case_reports.len();
        let passed = case_reports.iter().filter(|c| c.passed).count();
        let pass_rate = if total == 0 {
            1.0
        } else {
            passed as f64 / total as f64
        };

        let mut sums: HashMap<String, (f64, usize)> = HashMap::new();
        for case in &case_reports {
            for r in &case.metric_results {
                let entry = sums.entry(r.metric.clone()).or_insert((0.0, 0));
                entry.0 += r.score;
                entry.1 += 1;
            }
        }
        let average_scores = sums
            .into_iter()
            .map(|(metric, (sum, count))| (metric, sum / count as f64))
            .collect();

        EvalReport {
            cases: case_reports,
            pass_rate,
            average_scores,
        }
    }
}

/// One [`TestCase`]'s scores across every metric it was run against.
#[derive(Debug, Clone, PartialEq)]
pub struct CaseReport {
    /// The originating [`TestCase`]'s id, or a positional fallback (`case-{i}`)
    /// if it didn't set one.
    pub id: String,
    pub input: String,
    pub metric_results: Vec<MetricResult>,
    pub passed: bool,
}

/// The result of [`TestSuite::run`].
#[derive(Debug, Clone, PartialEq)]
pub struct EvalReport {
    pub cases: Vec<CaseReport>,
    pub pass_rate: f64,
    pub average_scores: HashMap<String, f64>,
}
