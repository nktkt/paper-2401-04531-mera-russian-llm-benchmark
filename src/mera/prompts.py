"""Prompt construction for MERA tasks.

Supports:
- Instruction-based prompts with task description
- Few-shot examples with standardized formatting
- Multiple prompt variants per task
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class PromptTemplate:
    """A prompt template for a MERA task.

    Attributes:
        instruction: Task instruction text.
        input_template: Format string for sample input (e.g., "Вопрос: {question}").
        output_prefix: Prefix before model answer (e.g., "Ответ:").
        variant_id: Prompt variant index.
    """

    instruction: str
    input_template: str
    output_prefix: str = "Ответ:"
    variant_id: int = 0


def format_few_shot(
    template: PromptTemplate,
    examples: list[dict],
    include_instruction: bool = True,
) -> str:
    """Format few-shot examples into a prompt prefix.

    Following the paper: only the first example includes the instruction;
    subsequent examples use generic formatting.

    Args:
        template: Prompt template.
        examples: List of example dicts with 'inputs' and 'outputs' keys.
        include_instruction: Whether to prepend instruction.

    Returns:
        Formatted few-shot string.
    """
    parts = []

    for i, example in enumerate(examples):
        if i == 0 and include_instruction:
            parts.append(template.instruction)
            parts.append("")

        # Format input
        if isinstance(example.get("inputs"), dict):
            try:
                input_text = template.input_template.format(**example["inputs"])
            except KeyError:
                input_text = str(example["inputs"])
        else:
            input_text = template.input_template.format(input=example.get("inputs", ""))

        parts.append(input_text)
        parts.append(f"{template.output_prefix} {example.get('outputs', '')}")
        parts.append("")

    return "\n".join(parts)


def build_prompt(
    template: PromptTemplate,
    sample: dict,
    few_shot_examples: list[dict] | None = None,
) -> str:
    """Build a complete evaluation prompt.

    Args:
        template: Prompt template.
        sample: The test sample with 'inputs' key.
        few_shot_examples: Optional few-shot examples.

    Returns:
        Complete prompt string ready for model input.
    """
    parts = []

    # Few-shot prefix
    if few_shot_examples:
        prefix = format_few_shot(template, few_shot_examples)
        parts.append(prefix)
    else:
        parts.append(template.instruction)
        parts.append("")

    # Test sample input
    if isinstance(sample.get("inputs"), dict):
        try:
            input_text = template.input_template.format(**sample["inputs"])
        except KeyError:
            input_text = str(sample["inputs"])
    else:
        input_text = template.input_template.format(input=sample.get("inputs", ""))

    parts.append(input_text)
    parts.append(template.output_prefix)

    return "\n".join(parts)
