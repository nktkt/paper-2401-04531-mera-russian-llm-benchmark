"""Data format utilities for MERA benchmark.

Standard JSON format from the paper:
{
    "instruction": "...",
    "inputs": {...},
    "outputs": "...",
    "meta": {"id": ..., ...}
}
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class MERASample:
    """A single MERA data sample in standard format."""

    instruction: str = ""
    inputs: dict | str = field(default_factory=dict)
    outputs: str = ""
    meta: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "instruction": self.instruction,
            "inputs": self.inputs,
            "outputs": self.outputs,
            "meta": self.meta,
        }

    @classmethod
    def from_dict(cls, d: dict) -> MERASample:
        return cls(
            instruction=d.get("instruction", ""),
            inputs=d.get("inputs", {}),
            outputs=d.get("outputs", ""),
            meta=d.get("meta", {}),
        )


def load_jsonl(path: str | Path) -> list[MERASample]:
    """Load samples from a JSONL file."""
    samples = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                samples.append(MERASample.from_dict(json.loads(line)))
    return samples


def save_jsonl(samples: list[MERASample], path: str | Path) -> None:
    """Save samples to a JSONL file."""
    with open(path, "w", encoding="utf-8") as f:
        for sample in samples:
            f.write(json.dumps(sample.to_dict(), ensure_ascii=False) + "\n")


def create_submission(
    task_name: str,
    predictions: list[dict],
    output_path: str | Path,
) -> None:
    """Create a submission file for the MERA leaderboard.

    Args:
        task_name: Name of the task.
        predictions: List of dicts with 'id' and 'prediction' keys.
        output_path: Path to write submission JSON.
    """
    submission = {
        "task": task_name,
        "predictions": predictions,
    }
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(submission, f, ensure_ascii=False, indent=2)
