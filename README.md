# MERA: A Comprehensive LLM Evaluation in Russian

A Python implementation of the MERA benchmark framework from:

> **MERA: A Comprehensive LLM Evaluation in Russian**
> Alena Fenogenova et al.
> arXiv: [2401.04531](https://arxiv.org/abs/2401.04531) (2024)

## What This Project Implements

MERA is an open benchmark for evaluating LLMs on 21 Russian-language tasks. This implementation provides:

1. **Task Registry** — All 21 tasks with complete metadata: category (problem-solving/exam/diagnostic), answer type, evaluation strategy, metrics, few-shot configuration, and test set sizes
2. **Evaluation Strategies** — Log-likelihood selection (classification/MC) and greedy generation evaluation
3. **Metrics** — Accuracy, F1 macro, Exact Match, Token F1, Matthews Correlation Coefficient, Pass@k, Grade Norm, Joint Detox Score
4. **Prompt System** — Template-based prompt construction with few-shot support following the paper's formatting rules
5. **Scoring Aggregation** — Per-task and overall scoring with diagnostic task exclusion, matching the paper's methodology
6. **Data Format** — Standardized JSON I/O (MERA sample format)

## What Is Included / Intentionally Omitted

### Included
- All 21 task definitions (11 problem-solving, 6 exam, 4 diagnostic)
- 8 evaluation metrics matching the paper
- Prompt construction with few-shot support
- Log-likelihood and generation evaluation pipelines
- Scoring aggregation with diagnostic exclusion
- 56 unit tests, 1 demo script
- Zero external dependencies (pure Python 3.10+)

### Intentionally Omitted
- Actual LLM inference (no model loading)
- Real Russian-language datasets
- lm-eval framework integration
- Leaderboard submission system
- Model-specific tokenization

## Project Structure

```
src/mera/
├── tasks.py           # 21 task definitions with metadata
├── metrics.py         # All evaluation metrics
├── prompts.py         # Prompt template construction
├── evaluation.py      # Log-likelihood + generation strategies
├── scoring.py         # Aggregate scoring
└── data_format.py     # JSON data I/O

tests/                 # 56 unit tests
examples/
└── demo_evaluation.py # Simulated benchmark evaluation
```

## Requirements

- Python >= 3.10 (no external dependencies)

## Installation

```bash
git clone <this-repo> && cd <this-repo>
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

## Usage

```python
from src.mera.tasks import get_all_tasks
from src.mera.evaluation import EvalSample, evaluate_task
from src.mera.scoring import aggregate_scores

registry = get_all_tasks()
task = registry.get("PARus")

samples = [
    EvalSample("1", {}, reference=0, log_probs={0: -0.5, 1: -1.5}),
]
results = evaluate_task(task, samples)
```

## Testing

```bash
python -m pytest tests/ -v
```

## Limitations

1. No LLM inference — framework evaluates pre-computed outputs only
2. Synthetic examples — real Russian datasets require MERA data repository
3. Simplified prompts — real prompt texts not included
4. No lm-eval integration

## Disclaimer

This is an **unofficial implementation** for educational purposes. For the official benchmark, see https://mera.a-ai.ru/.
