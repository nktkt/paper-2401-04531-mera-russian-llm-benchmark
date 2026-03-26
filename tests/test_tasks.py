"""Tests for task registry."""

from src.mera.tasks import TaskCategory, get_all_tasks


class TestTaskRegistry:
    def test_total_count(self):
        reg = get_all_tasks()
        assert reg.num_tasks == 21

    def test_scored_count(self):
        reg = get_all_tasks()
        assert reg.num_scored == 17  # 21 - 4 diagnostic

    def test_diagnostic_count(self):
        reg = get_all_tasks()
        assert len(reg.diagnostic_tasks()) == 4

    def test_problem_solving_count(self):
        reg = get_all_tasks()
        ps = reg.list_tasks(TaskCategory.PROBLEM_SOLVING)
        assert len(ps) == 11

    def test_exam_count(self):
        reg = get_all_tasks()
        ex = reg.list_tasks(TaskCategory.EXAM)
        assert len(ex) == 6

    def test_get_existing(self):
        reg = get_all_tasks()
        task = reg.get("MathLogicQA")
        assert task.name == "MathLogicQA"
        assert task.few_shot == 5

    def test_get_nonexistent(self):
        reg = get_all_tasks()
        try:
            reg.get("NonExistent")
            assert False, "Should raise KeyError"
        except KeyError:
            pass

    def test_all_tasks_have_metrics(self):
        reg = get_all_tasks()
        for task in reg.list_tasks():
            assert len(task.metrics) > 0, f"{task.name} has no metrics"

    def test_all_tasks_have_test_size(self):
        reg = get_all_tasks()
        for task in reg.list_tasks():
            assert task.test_size > 0, f"{task.name} has zero test_size"
