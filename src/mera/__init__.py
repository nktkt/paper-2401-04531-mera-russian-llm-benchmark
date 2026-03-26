"""MERA: A Comprehensive LLM Evaluation in Russian.

Benchmark with 21 tasks across problem-solving, exam-based, and diagnostic
categories for evaluating Russian-language LLMs.
"""

from src.mera.tasks import TaskRegistry as TaskRegistry
from src.mera.tasks import get_all_tasks as get_all_tasks
