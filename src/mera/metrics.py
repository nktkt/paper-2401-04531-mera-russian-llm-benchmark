"""Evaluation metrics for MERA benchmark.

Implements: Accuracy, F1 macro, Exact Match, Token F1,
Matthews Correlation Coefficient (MCC), Pass@k, Grade Norm, Joint Score.
"""

from __future__ import annotations

import math
from collections import Counter


def accuracy(predictions: list, references: list) -> float:
    """Standard accuracy: fraction of correct predictions."""
    if not predictions:
        return 0.0
    correct = sum(1 for p, r in zip(predictions, references) if p == r)
    return correct / len(predictions)


def f1_macro(predictions: list, references: list) -> float:
    """Macro-averaged F1 score across all classes."""
    if not predictions:
        return 0.0
    classes = sorted(set(references) | set(predictions))
    f1_scores = []
    for cls in classes:
        tp = sum(1 for p, r in zip(predictions, references) if p == cls and r == cls)
        fp = sum(1 for p, r in zip(predictions, references) if p == cls and r != cls)
        fn = sum(1 for p, r in zip(predictions, references) if p != cls and r == cls)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        f1_scores.append(f1)
    return sum(f1_scores) / len(f1_scores) if f1_scores else 0.0


def exact_match(predictions: list[str], references: list[str]) -> float:
    """Exact match: fraction of predictions that exactly match reference."""
    if not predictions:
        return 0.0
    correct = sum(
        1 for p, r in zip(predictions, references)
        if str(p).strip().lower() == str(r).strip().lower()
    )
    return correct / len(predictions)


def token_f1(prediction: str, reference: str) -> float:
    """Token-level F1 between a single prediction and reference."""
    pred_tokens = prediction.strip().lower().split()
    ref_tokens = reference.strip().lower().split()
    if not pred_tokens or not ref_tokens:
        return float(pred_tokens == ref_tokens)
    common = Counter(pred_tokens) & Counter(ref_tokens)
    num_common = sum(common.values())
    if num_common == 0:
        return 0.0
    precision = num_common / len(pred_tokens)
    recall = num_common / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


def avg_token_f1(predictions: list[str], references: list[str]) -> float:
    """Average token-level F1 across samples."""
    if not predictions:
        return 0.0
    scores = [token_f1(p, r) for p, r in zip(predictions, references)]
    return sum(scores) / len(scores)


def matthews_correlation_coefficient(predictions: list, references: list) -> float:
    """Matthews Correlation Coefficient for binary classification."""
    if not predictions:
        return 0.0
    tp = sum(1 for p, r in zip(predictions, references) if p == 1 and r == 1)
    tn = sum(1 for p, r in zip(predictions, references) if p == 0 and r == 0)
    fp = sum(1 for p, r in zip(predictions, references) if p == 1 and r == 0)
    fn = sum(1 for p, r in zip(predictions, references) if p == 0 and r == 1)
    denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    if denom == 0:
        return 0.0
    return (tp * tn - fp * fn) / denom


def pass_at_k(n: int, c: int, k: int) -> float:
    """Pass@k metric for code generation.

    Args:
        n: Total number of generated samples.
        c: Number of correct samples.
        k: k value for pass@k.

    Returns:
        Probability that at least one of k samples is correct.
    """
    if n < k:
        return float(c > 0)
    if c == 0:
        return 0.0
    if c >= n:
        return 1.0
    # 1 - C(n-c, k) / C(n, k)
    result = 1.0
    for i in range(k):
        result *= (n - c - i) / (n - i)
    return 1.0 - result


def grade_norm(raw_score: float, max_score: float = 34.0) -> float:
    """Grade normalization for USE (Unified State Exam).

    Normalizes raw score to the 0-1 range based on max possible score.
    """
    if max_score <= 0:
        return 0.0
    return max(0.0, min(1.0, raw_score / max_score))


def joint_detox_score(
    sta: float, sim: float, fl: float,
) -> float:
    """Joint score for ruDetox task.

    Combines Style Transfer Accuracy (STA), Semantic Similarity (SIM),
    and Fluency (FL).

    Args:
        sta: Style Transfer Accuracy (0-1).
        sim: Semantic Similarity (0-1).
        fl: Fluency score (0-1).

    Returns:
        Joint score = STA * SIM * FL.
    """
    return sta * sim * fl


# Metric dispatch table
METRIC_FUNCTIONS = {
    "accuracy": accuracy,
    "f1_macro": f1_macro,
    "em": exact_match,
    "f1": avg_token_f1,
    "mcc": matthews_correlation_coefficient,
    "grade_norm": lambda p, r: grade_norm(sum(p) / max(len(p), 1)),
    "joint_score": lambda p, r: sum(p) / max(len(p), 1),  # Pre-computed
}


def compute_metric(
    metric_name: str, predictions: list, references: list,
) -> float:
    """Compute a named metric.

    Args:
        metric_name: One of the metric names in METRIC_FUNCTIONS.
        predictions: Model predictions.
        references: Ground truth.

    Returns:
        Metric value.
    """
    if metric_name.startswith("pass_at_"):
        k = int(metric_name.split("_")[-1])
        # Aggregate pass@k over all samples
        total = 0.0
        count = 0
        for p, r in zip(predictions, references):
            n = len(p) if isinstance(p, list) else 1
            c = sum(1 for x in (p if isinstance(p, list) else [p]) if x == r)
            total += pass_at_k(n, c, k)
            count += 1
        return total / max(count, 1)

    fn = METRIC_FUNCTIONS.get(metric_name)
    if fn is None:
        raise ValueError(f"Unknown metric: {metric_name}")
    return fn(predictions, references)
