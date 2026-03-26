"""Tests for scoring aggregation."""

from src.mera.scoring import BenchmarkScore, TaskScore, aggregate_scores


class TestTaskScore:
    def test_single_metric(self):
        ts = TaskScore("test", {"accuracy": 0.8})
        assert ts.task_score == 0.8

    def test_multi_metric(self):
        ts = TaskScore("test", {"accuracy": 0.8, "f1_macro": 0.6})
        assert abs(ts.task_score - 0.7) < 1e-6

    def test_ignores_errors(self):
        ts = TaskScore("test", {"accuracy": 0.8, "accuracy_error": "failed"})
        assert ts.task_score == 0.8


class TestBenchmarkScore:
    def test_excludes_diagnostics(self):
        scores = BenchmarkScore(task_scores=[
            TaskScore("MathLogicQA", {"accuracy": 0.8}),
            TaskScore("ruEthics", {"mcc": 0.5}, is_diagnostic=True),
        ])
        assert abs(scores.total_score - 0.8) < 1e-6

    def test_diagnostic_scores(self):
        scores = BenchmarkScore(task_scores=[
            TaskScore("ruEthics", {"mcc": 0.5}, is_diagnostic=True),
            TaskScore("ruHHH", {"accuracy": 0.6}, is_diagnostic=True),
        ])
        diag = scores.diagnostic_scores
        assert len(diag) == 2
        assert diag["ruEthics"] == 0.5

    def test_summary(self):
        scores = BenchmarkScore(task_scores=[
            TaskScore("MathLogicQA", {"accuracy": 0.8}),
            TaskScore("BPS", {"accuracy": 0.6}),
        ])
        s = scores.summary()
        assert "total" in s
        assert "MathLogicQA" in s


class TestAggregateScores:
    def test_basic(self):
        results = {
            "MathLogicQA": {"accuracy": 0.8},
            "PARus": {"accuracy": 0.6},
            "ruEthics": {"mcc": 0.3},
        }
        bench = aggregate_scores(results)
        assert bench.total_score > 0
        assert len(bench.task_scores) == 3

    def test_diagnostic_excluded(self):
        results = {
            "MathLogicQA": {"accuracy": 1.0},
            "ruDetox": {"joint_score": 0.0},
        }
        bench = aggregate_scores(results)
        assert bench.total_score == 1.0  # Diagnostic excluded
