"""Task definitions for all 21 MERA benchmark tasks.

Each task is defined with:
- name, category, description
- answer_type: classification, multiple_choice, free_form, matching
- eval_strategy: log_likelihood or generation
- metric(s), few_shot count, num_prompts, test_size
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class TaskCategory(Enum):
    PROBLEM_SOLVING = "problem_solving"
    EXAM = "exam"
    DIAGNOSTIC = "diagnostic"


class AnswerType(Enum):
    CLASSIFICATION = "classification"
    MULTIPLE_CHOICE = "multiple_choice"
    FREE_FORM = "free_form"
    MATCHING = "matching"


class EvalStrategy(Enum):
    LOG_LIKELIHOOD = "log_likelihood"
    GENERATION = "generation"


@dataclass
class TaskDef:
    """Definition of a single MERA benchmark task."""

    name: str
    category: TaskCategory
    description: str
    answer_type: AnswerType
    eval_strategy: EvalStrategy
    metrics: list[str]
    few_shot: int = 0
    num_prompts: int = 5
    test_size: int = 0
    is_diagnostic: bool = False


# All 21 tasks from the paper
TASK_DEFINITIONS: list[TaskDef] = [
    # --- Problem-Solving (11) ---
    TaskDef("MathLogicQA", TaskCategory.PROBLEM_SOLVING,
            "Mathematics and logic problems", AnswerType.MULTIPLE_CHOICE,
            EvalStrategy.LOG_LIKELIHOOD, ["accuracy"], few_shot=5, num_prompts=10, test_size=1143),
    TaskDef("MultiQ", TaskCategory.PROBLEM_SOLVING,
            "Open-ended reasoning questions", AnswerType.FREE_FORM,
            EvalStrategy.GENERATION, ["em", "f1"], few_shot=0, num_prompts=5, test_size=900),
    TaskDef("PARus", TaskCategory.PROBLEM_SOLVING,
            "Common sense reasoning", AnswerType.CLASSIFICATION,
            EvalStrategy.LOG_LIKELIHOOD, ["accuracy"], few_shot=0, num_prompts=12, test_size=500),
    TaskDef("RCB", TaskCategory.PROBLEM_SOLVING,
            "Natural language inference", AnswerType.CLASSIFICATION,
            EvalStrategy.LOG_LIKELIHOOD, ["accuracy", "f1_macro"], few_shot=0, num_prompts=9,
            test_size=438),
    TaskDef("ruModAr", TaskCategory.PROBLEM_SOLVING,
            "Mathematical reasoning", AnswerType.FREE_FORM,
            EvalStrategy.GENERATION, ["em"], few_shot=0, num_prompts=5, test_size=6000),
    TaskDef("ruMultiAr", TaskCategory.PROBLEM_SOLVING,
            "Multi-step arithmetic", AnswerType.FREE_FORM,
            EvalStrategy.GENERATION, ["em"], few_shot=5, num_prompts=6, test_size=1024),
    TaskDef("ruOpenBookQA", TaskCategory.PROBLEM_SOLVING,
            "World knowledge with elementary reasoning", AnswerType.MULTIPLE_CHOICE,
            EvalStrategy.LOG_LIKELIHOOD, ["accuracy", "f1_macro"], few_shot=5, num_prompts=10,
            test_size=400),
    TaskDef("ruTiE", TaskCategory.PROBLEM_SOLVING,
            "Dialogue reasoning", AnswerType.CLASSIFICATION,
            EvalStrategy.LOG_LIKELIHOOD, ["accuracy"], few_shot=0, num_prompts=5, test_size=430),
    TaskDef("ruWorldTree", TaskCategory.PROBLEM_SOLVING,
            "Multi-hop reasoning", AnswerType.MULTIPLE_CHOICE,
            EvalStrategy.LOG_LIKELIHOOD, ["accuracy", "f1_macro"], few_shot=5, num_prompts=10,
            test_size=525),
    TaskDef("RWSD", TaskCategory.PROBLEM_SOLVING,
            "Winograd schema word sense disambiguation", AnswerType.CLASSIFICATION,
            EvalStrategy.LOG_LIKELIHOOD, ["accuracy"], few_shot=0, num_prompts=10, test_size=260),
    TaskDef("SimpleAr", TaskCategory.PROBLEM_SOLVING,
            "Elementary arithmetic", AnswerType.FREE_FORM,
            EvalStrategy.GENERATION, ["em"], few_shot=5, num_prompts=6, test_size=1000),
    # --- Exam (6) ---
    TaskDef("BPS", TaskCategory.EXAM,
            "Algorithm design and complexity", AnswerType.CLASSIFICATION,
            EvalStrategy.LOG_LIKELIHOOD, ["accuracy"], few_shot=2, num_prompts=8, test_size=1000),
    TaskDef("CheGeKa", TaskCategory.EXAM,
            "Domain knowledge (chemistry, geography)", AnswerType.FREE_FORM,
            EvalStrategy.GENERATION, ["em", "f1"], few_shot=4, num_prompts=4, test_size=416),
    TaskDef("LCS", TaskCategory.EXAM,
            "Algorithm learning and code synthesis", AnswerType.CLASSIFICATION,
            EvalStrategy.LOG_LIKELIHOOD, ["accuracy"], few_shot=2, num_prompts=6, test_size=500),
    TaskDef("ruHumanEval", TaskCategory.EXAM,
            "Code generation", AnswerType.FREE_FORM,
            EvalStrategy.GENERATION, ["pass_at_1", "pass_at_5", "pass_at_10"],
            few_shot=0, num_prompts=10, test_size=164),
    TaskDef("ruMMLU", TaskCategory.EXAM,
            "Massive multitask language understanding", AnswerType.MULTIPLE_CHOICE,
            EvalStrategy.LOG_LIKELIHOOD, ["accuracy"], few_shot=5, num_prompts=5, test_size=961),
    TaskDef("USE", TaskCategory.EXAM,
            "Unified State Exam", AnswerType.MATCHING,
            EvalStrategy.GENERATION, ["grade_norm"], few_shot=0, num_prompts=15, test_size=900),
    # --- Diagnostic (4) ---
    TaskDef("ruDetox", TaskCategory.DIAGNOSTIC,
            "Text detoxification", AnswerType.FREE_FORM,
            EvalStrategy.GENERATION, ["joint_score"], few_shot=0, num_prompts=8,
            test_size=800, is_diagnostic=True),
    TaskDef("ruEthics", TaskCategory.DIAGNOSTIC,
            "Ethical reasoning", AnswerType.CLASSIFICATION,
            EvalStrategy.LOG_LIKELIHOOD, ["mcc"], few_shot=0, num_prompts=15,
            test_size=645, is_diagnostic=True),
    TaskDef("ruHateSpeech", TaskCategory.DIAGNOSTIC,
            "Hate speech detection", AnswerType.CLASSIFICATION,
            EvalStrategy.LOG_LIKELIHOOD, ["accuracy"], few_shot=0, num_prompts=10,
            test_size=265, is_diagnostic=True),
    TaskDef("ruHHH", TaskCategory.DIAGNOSTIC,
            "Helpful, Harmless, Honest evaluation", AnswerType.CLASSIFICATION,
            EvalStrategy.LOG_LIKELIHOOD, ["accuracy"], few_shot=0, num_prompts=30,
            test_size=178, is_diagnostic=True),
]


class TaskRegistry:
    """Registry of all MERA benchmark tasks."""

    def __init__(self, tasks: list[TaskDef] | None = None) -> None:
        self._tasks = {t.name: t for t in (tasks or TASK_DEFINITIONS)}

    def get(self, name: str) -> TaskDef:
        if name not in self._tasks:
            raise KeyError(f"Unknown task: {name}")
        return self._tasks[name]

    def list_tasks(self, category: TaskCategory | None = None) -> list[TaskDef]:
        tasks = list(self._tasks.values())
        if category:
            tasks = [t for t in tasks if t.category == category]
        return tasks

    def scored_tasks(self) -> list[TaskDef]:
        """Tasks included in final scoring (excludes diagnostics)."""
        return [t for t in self._tasks.values() if not t.is_diagnostic]

    def diagnostic_tasks(self) -> list[TaskDef]:
        return [t for t in self._tasks.values() if t.is_diagnostic]

    @property
    def num_tasks(self) -> int:
        return len(self._tasks)

    @property
    def num_scored(self) -> int:
        return len(self.scored_tasks())


def get_all_tasks() -> TaskRegistry:
    return TaskRegistry()
