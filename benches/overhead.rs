use criterion::{Criterion, criterion_group, criterion_main};
use evalflow::metrics::{ExactMatch, F1Score};
use evalflow::{TestCase, TestSuite};
use tokio::runtime::Runtime;

fn suite_100_cases() -> TestSuite {
    let mut suite = TestSuite::new()
        .metric(ExactMatch)
        .metric(F1Score::default());
    for i in 0..100 {
        suite = suite.case(
            TestCase::new(format!("q{i}"), format!("the answer is {i}"))
                .expected(format!("the answer is {i}")),
        );
    }
    suite
}

fn bench_run_100_cases_2_sync_metrics(c: &mut Criterion) {
    let rt = Runtime::new().unwrap();
    let suite = suite_100_cases();
    c.bench_function("TestSuite::run, 100 cases, 2 sync metrics", |b| {
        b.to_async(&rt).iter(|| async { suite.run().await });
    });
}

criterion_group!(benches, bench_run_100_cases_2_sync_metrics);
criterion_main!(benches);
