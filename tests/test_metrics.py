"""Tests for evaluation metrics."""

from src.mera.metrics import (
    accuracy,
    compute_metric,
    exact_match,
    f1_macro,
    grade_norm,
    joint_detox_score,
    matthews_correlation_coefficient,
    pass_at_k,
    token_f1,
)


class TestAccuracy:
    def test_perfect(self):
        assert accuracy([1, 2, 3], [1, 2, 3]) == 1.0

    def test_zero(self):
        assert accuracy([1, 2, 3], [4, 5, 6]) == 0.0

    def test_partial(self):
        assert accuracy([1, 2, 3], [1, 2, 0]) == 2 / 3

    def test_empty(self):
        assert accuracy([], []) == 0.0


class TestF1Macro:
    def test_perfect(self):
        assert f1_macro([0, 1, 2], [0, 1, 2]) == 1.0

    def test_zero(self):
        assert f1_macro([0, 0, 0], [1, 1, 1]) == 0.0

    def test_binary(self):
        preds = [1, 1, 0, 0]
        refs = [1, 0, 1, 0]
        f1 = f1_macro(preds, refs)
        assert 0 < f1 < 1


class TestExactMatch:
    def test_perfect(self):
        assert exact_match(["hello", "world"], ["hello", "world"]) == 1.0

    def test_case_insensitive(self):
        assert exact_match(["Hello"], ["hello"]) == 1.0

    def test_whitespace(self):
        assert exact_match(["  hello  "], ["hello"]) == 1.0


class TestTokenF1:
    def test_perfect(self):
        assert token_f1("hello world", "hello world") == 1.0

    def test_partial(self):
        f1 = token_f1("hello world foo", "hello world bar")
        assert 0 < f1 < 1

    def test_no_overlap(self):
        assert token_f1("foo", "bar") == 0.0


class TestMCC:
    def test_perfect(self):
        assert matthews_correlation_coefficient([1, 0, 1, 0], [1, 0, 1, 0]) == 1.0

    def test_inverse(self):
        mcc = matthews_correlation_coefficient([0, 1, 0, 1], [1, 0, 1, 0])
        assert mcc == -1.0

    def test_random(self):
        mcc = matthews_correlation_coefficient([1, 1, 0, 0], [1, 0, 1, 0])
        assert -1 <= mcc <= 1


class TestPassAtK:
    def test_all_correct(self):
        assert pass_at_k(10, 10, 1) == 1.0

    def test_none_correct(self):
        assert pass_at_k(10, 0, 1) == 0.0

    def test_half_correct(self):
        score = pass_at_k(10, 5, 1)
        assert 0 < score < 1

    def test_k_equals_n(self):
        assert pass_at_k(5, 3, 5) == 1.0


class TestGradeNorm:
    def test_full(self):
        assert grade_norm(34.0, 34.0) == 1.0

    def test_zero(self):
        assert grade_norm(0.0, 34.0) == 0.0

    def test_half(self):
        assert abs(grade_norm(17.0, 34.0) - 0.5) < 1e-6


class TestJointDetoxScore:
    def test_perfect(self):
        assert joint_detox_score(1.0, 1.0, 1.0) == 1.0

    def test_zero(self):
        assert joint_detox_score(0.0, 1.0, 1.0) == 0.0

    def test_partial(self):
        score = joint_detox_score(0.8, 0.9, 0.7)
        assert abs(score - 0.8 * 0.9 * 0.7) < 1e-6


class TestComputeMetric:
    def test_accuracy(self):
        assert compute_metric("accuracy", [1, 2], [1, 2]) == 1.0

    def test_em(self):
        assert compute_metric("em", ["hello"], ["hello"]) == 1.0

    def test_unknown(self):
        try:
            compute_metric("unknown_metric", [], [])
            assert False
        except ValueError:
            pass
