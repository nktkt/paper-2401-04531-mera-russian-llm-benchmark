"""Scoring aggregation for MERA benchmark.

From the paper:
1. Compute metrics for each task
2. For multi-metric tasks, average the metrics
3. Average task scores (excluding diagnostics)
4. ruMMLU domains are averaged separately
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class TaskScore:
    """Score for a single task."""

    task_name: str
    metrics: dict[str, float] = field(default_factory=dict)
    is_diagnostic: bool = False

    @property
    def task_score(self) -> float:
        """Average of all metrics for this task."""
        valid = {k: v for k, v in self.metrics.items() if not k.endswith("_error")}
        if not valid:
            return 0.0
        return sum(valid.values()) / len(valid)


@dataclass
class BenchmarkScore:
    """Aggregate benchmark score."""

    task_scores: list[TaskScore] = field(default_factory=list)

    @property
    def total_score(self) -> float:
        """Average of non-diagnostic task scores."""
        scored = [ts for ts in self.task_scores if not ts.is_diagnostic]
        if not scored:
            return 0.0
        return sum(ts.task_score for ts in scored) / len(scored)

    @property
    def problem_solving_score(self) -> float:
        """Average of problem-solving task scores."""
        ps = [
            ts for ts in self.task_scores
            if not ts.is_diagnostic and ts.task_name in _PROBLEM_SOLVING_TASKS
        ]
        if not ps:
            return 0.0
        return sum(ts.task_score for ts in ps) / len(ps)

    @property
    def exam_score(self) -> float:
        """Average of exam task scores."""
        ex = [
            ts for ts in self.task_scores
            if not ts.is_diagnostic and ts.task_name in _EXAM_TASKS
        ]
        if not ex:
            return 0.0
        return sum(ts.task_score for ts in ex) / len(ex)

    @property
    def diagnostic_scores(self) -> dict[str, float]:
        """Diagnostic task scores (reported separately)."""
        return {
            ts.task_name: ts.task_score
            for ts in self.task_scores
            if ts.is_diagnostic
        }

    def summary(self) -> dict[str, float]:
        """Complete scoring summary."""
        result = {
            "total": self.total_score,
            "problem_solving": self.problem_solving_score,
            "exam": self.exam_score,
        }
        for ts in self.task_scores:
            result[ts.task_name] = ts.task_score
        return result


_PROBLEM_SOLVING_TASKS = {
    "MathLogicQA", "MultiQ", "PARus", "RCB", "ruModAr", "ruMultiAr",
    "ruOpenBookQA", "ruTiE", "ruWorldTree", "RWSD", "SimpleAr",
}

_EXAM_TASKS = {"BPS", "CheGeKa", "LCS", "ruHumanEval", "ruMMLU", "USE"}


def aggregate_scores(task_results: dict[str, dict[str, float]]) -> BenchmarkScore:
    """Aggregate per-task results into benchmark score.

    Args:
        task_results: Dict mapping task_name -> {metric_name: score}.

    Returns:
        BenchmarkScore with all task and aggregate scores.
    """
    from src.mera.tasks import get_all_tasks

    registry = get_all_tasks()
    scores = []

    for task_name, metrics in task_results.items():
        try:
            task_def = registry.get(task_name)
            is_diag = task_def.is_diagnostic
        except KeyError:
            is_diag = False

        scores.append(TaskScore(
            task_name=task_name,
            metrics=metrics,
            is_diagnostic=is_diag,
        ))

    return BenchmarkScore(task_scores=scores)
