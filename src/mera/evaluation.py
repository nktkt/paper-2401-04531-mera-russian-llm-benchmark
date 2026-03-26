"""Evaluation strategies for MERA benchmark.

Two strategies from the paper:
1. Log-Likelihood: Select continuation with highest log-prob (classification/MC)
2. Generation: Greedy decoding until EOS (free-form/complex)
"""

from __future__ import annotations

from dataclasses import dataclass

from src.mera.metrics import compute_metric
from src.mera.tasks import EvalStrategy, TaskDef


@dataclass
class EvalSample:
    """A single evaluation sample with model outputs.

    Attributes:
        sample_id: Unique sample identifier.
        inputs: Raw input data.
        reference: Ground truth answer.
        prediction: Model prediction (selected option or generated text).
        log_probs: Log-probabilities for each option (for LL strategy).
    """

    sample_id: str
    inputs: dict | str
    reference: str | int | float
    prediction: str | int | float | None = None
    log_probs: dict[str, float] | None = None


def log_likelihood_select(sample: EvalSample) -> str | int:
    """Select the option with highest log-likelihood.

    LL(cont) = sum of per-token log p(x_i | x_{<i}) for continuation tokens.

    Args:
        sample: Evaluation sample with log_probs dict {option: log_prob}.

    Returns:
        The option key with the highest log-probability.
    """
    if not sample.log_probs:
        raise ValueError("No log_probs provided for log-likelihood evaluation")
    return max(sample.log_probs, key=sample.log_probs.get)  # type: ignore[arg-type]


def evaluate_task(
    task: TaskDef,
    samples: list[EvalSample],
) -> dict[str, float]:
    """Evaluate a complete task.

    Args:
        task: Task definition.
        samples: List of evaluated samples.

    Returns:
        Dictionary mapping metric_name -> score.
    """
    # Apply evaluation strategy to get predictions
    for sample in samples:
        if sample.prediction is not None:
            continue
        if task.eval_strategy == EvalStrategy.LOG_LIKELIHOOD:
            sample.prediction = log_likelihood_select(sample)
        # For generation, prediction should already be set

    predictions = [s.prediction for s in samples]
    references = [s.reference for s in samples]

    # Compute all metrics for this task
    results = {}
    for metric_name in task.metrics:
        try:
            score = compute_metric(metric_name, predictions, references)
            results[metric_name] = score
        except Exception as e:
            results[metric_name] = 0.0
            results[f"{metric_name}_error"] = str(e)

    return results
