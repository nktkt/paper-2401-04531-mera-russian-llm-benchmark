"""Tests for evaluation strategies."""

from src.mera.evaluation import EvalSample, evaluate_task, log_likelihood_select
from src.mera.tasks import get_all_tasks


class TestLogLikelihood:
    def test_selects_highest(self):
        sample = EvalSample(
            sample_id="1", inputs={}, reference="B",
            log_probs={"A": -2.0, "B": -0.5, "C": -3.0},
        )
        assert log_likelihood_select(sample) == "B"

    def test_no_log_probs_raises(self):
        sample = EvalSample(sample_id="1", inputs={}, reference="A")
        try:
            log_likelihood_select(sample)
            assert False
        except ValueError:
            pass


class TestEvaluateTask:
    def test_classification_task(self):
        reg = get_all_tasks()
        task = reg.get("PARus")

        samples = [
            EvalSample("1", {}, reference=0, log_probs={0: -0.5, 1: -1.5}),
            EvalSample("2", {}, reference=1, log_probs={0: -2.0, 1: -0.3}),
            EvalSample("3", {}, reference=0, log_probs={0: -0.1, 1: -3.0}),
        ]
        results = evaluate_task(task, samples)
        assert "accuracy" in results
        assert results["accuracy"] == 1.0  # All correct

    def test_generation_task(self):
        reg = get_all_tasks()
        task = reg.get("MultiQ")

        samples = [
            EvalSample("1", {}, reference="hello", prediction="hello"),
            EvalSample("2", {}, reference="world", prediction="world"),
        ]
        results = evaluate_task(task, samples)
        assert "em" in results
        assert results["em"] == 1.0

    def test_partial_accuracy(self):
        reg = get_all_tasks()
        task = reg.get("RWSD")

        samples = [
            EvalSample("1", {}, reference=0, log_probs={0: -0.5, 1: -1.5}),
            EvalSample("2", {}, reference=1, log_probs={0: -0.3, 1: -2.0}),  # Wrong
        ]
        results = evaluate_task(task, samples)
        assert results["accuracy"] == 0.5
