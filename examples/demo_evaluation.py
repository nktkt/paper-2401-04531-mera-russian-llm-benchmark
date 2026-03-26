#!/usr/bin/env python3
"""Demo: MERA benchmark evaluation with mock model outputs.

Simulates evaluating a model on several MERA tasks and computing
the aggregate benchmark score.
"""

import random

from src.mera.evaluation import EvalSample, evaluate_task
from src.mera.scoring import aggregate_scores
from src.mera.tasks import TaskCategory, get_all_tasks


def main():
    print("=" * 70)
    print("MERA Benchmark Evaluation Demo")
    print("=" * 70)

    registry = get_all_tasks()
    print(f"\nTotal tasks: {registry.num_tasks}")
    print(f"Scored tasks: {registry.num_scored}")
    print(f"Diagnostic tasks: {len(registry.diagnostic_tasks())}")

    # Print task summary
    print("\n--- Tasks by Category ---")
    for cat in TaskCategory:
        tasks = registry.list_tasks(cat)
        print(f"\n{cat.value} ({len(tasks)} tasks):")
        for t in tasks:
            print(f"  {t.name:<20} {t.eval_strategy.value:<16} "
                  f"metrics={t.metrics}  few_shot={t.few_shot}")

    # Simulate evaluation on a subset of tasks
    print("\n--- Simulated Evaluation ---")
    random.seed(42)
    task_results = {}

    # Evaluate classification tasks with mock log-probs
    for task_name in ["MathLogicQA", "PARus", "RCB", "RWSD", "BPS", "ruMMLU"]:
        task = registry.get(task_name)
        options = list(range(4))
        samples = []
        for i in range(20):
            ref = random.choice(options)
            # Mock: model is 70% accurate
            log_probs = {
                opt: -0.3 if opt == ref and random.random() < 0.7 else -2.0 + random.random()
                for opt in options
            }
            samples.append(EvalSample(str(i), {}, reference=ref, log_probs=log_probs))
        results = evaluate_task(task, samples)
        task_results[task_name] = results
        print(f"  {task_name:<20} {results}")

    # Evaluate generation tasks with mock predictions
    for task_name in ["MultiQ", "ruModAr", "SimpleAr"]:
        task = registry.get(task_name)
        samples = []
        for i in range(20):
            ref = str(random.randint(0, 100))
            pred = ref if random.random() < 0.5 else str(random.randint(0, 100))
            samples.append(EvalSample(str(i), {}, reference=ref, prediction=pred))
        results = evaluate_task(task, samples)
        task_results[task_name] = results
        print(f"  {task_name:<20} {results}")

    # Diagnostic task
    task = registry.get("ruEthics")
    samples = [
        EvalSample(str(i), {}, reference=random.choice([0, 1]),
                   log_probs={0: random.uniform(-3, 0), 1: random.uniform(-3, 0)})
        for i in range(20)
    ]
    results = evaluate_task(task, samples)
    task_results["ruEthics"] = results
    print(f"  {'ruEthics':<20} {results}")

    # Aggregate scores
    print("\n--- Aggregate Scores ---")
    bench = aggregate_scores(task_results)
    summary = bench.summary()
    print(f"  Total score:          {summary['total']:.3f}")
    print(f"  Problem-solving:      {summary['problem_solving']:.3f}")
    print(f"  Exam:                 {summary['exam']:.3f}")
    print(f"  Diagnostics:          {bench.diagnostic_scores}")

    print("\nDone!")


if __name__ == "__main__":
    main()
