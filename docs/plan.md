# Implementation Plan

## Paper
**Title:** MERA: A Comprehensive LLM Evaluation in Russian
**Authors:** Alena Fenogenova et al. (19 authors)
**arXiv:** 2401.04531v3 (2024)

## Summary
MERA is an open benchmark for evaluating LLMs on Russian-language tasks. It features 21 tasks across 3 categories (problem-solving, exam-based, diagnostic), covering 10 core skills. The benchmark uses two evaluation strategies (log-likelihood, greedy generation), multiple prompt variants per task, and a standardized scoring system.

## MVP Scope
1. **Task registry** — All 21 tasks with metadata (category, metric, few-shot count, answer type)
2. **Evaluation strategies** — Log-likelihood scoring and greedy generation
3. **Metrics** — Accuracy, F1 (macro), Exact Match, MCC, Pass@k, Grade norm, Joint score
4. **Prompt system** — Template-based prompt construction with few-shot support
5. **Data format** — Standardized JSON I/O matching the paper's format
6. **Scoring aggregation** — Per-task and overall scoring as described in the paper
7. **Mock evaluation** — Demo with mock model outputs

### Non-goals
- Actual LLM inference (no model loading)
- Real Russian-language datasets (use synthetic examples)
- Leaderboard submission system
- lm-eval framework integration

## Architecture
```
src/mera/
├── __init__.py
├── tasks.py           # 21 task definitions with metadata
├── metrics.py         # All evaluation metrics
├── prompts.py         # Prompt template construction
├── evaluation.py      # Log-likelihood + greedy generation strategies
├── scoring.py         # Per-task and aggregate scoring
└── data_format.py     # JSON data I/O
```

## Test Plan
- test_tasks.py: Task registry, metadata validation
- test_metrics.py: All metric computations
- test_prompts.py: Prompt construction, few-shot formatting
- test_evaluation.py: Evaluation strategy selection, scoring pipeline
- test_scoring.py: Aggregation, diagnostic exclusion
