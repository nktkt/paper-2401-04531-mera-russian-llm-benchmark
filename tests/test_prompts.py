"""Tests for prompt construction."""

from src.mera.prompts import PromptTemplate, build_prompt, format_few_shot


class TestFormatFewShot:
    def test_basic(self):
        template = PromptTemplate(
            instruction="Answer the question.",
            input_template="Q: {input}",
        )
        examples = [
            {"inputs": "What is 2+2?", "outputs": "4"},
            {"inputs": "What is 3+3?", "outputs": "6"},
        ]
        result = format_few_shot(template, examples)
        assert "Answer the question." in result
        assert "Q: What is 2+2?" in result
        assert "4" in result

    def test_instruction_only_first(self):
        template = PromptTemplate(
            instruction="INSTRUCTION",
            input_template="Q: {input}",
        )
        examples = [
            {"inputs": "a", "outputs": "1"},
            {"inputs": "b", "outputs": "2"},
        ]
        result = format_few_shot(template, examples)
        assert result.count("INSTRUCTION") == 1


class TestBuildPrompt:
    def test_zero_shot(self):
        template = PromptTemplate(
            instruction="Solve:", input_template="Problem: {input}",
        )
        sample = {"inputs": "2+2"}
        prompt = build_prompt(template, sample)
        assert "Solve:" in prompt
        assert "Problem: 2+2" in prompt
        assert prompt.endswith("Ответ:")

    def test_few_shot(self):
        template = PromptTemplate(
            instruction="Solve:", input_template="P: {input}",
        )
        examples = [{"inputs": "1+1", "outputs": "2"}]
        sample = {"inputs": "3+3"}
        prompt = build_prompt(template, sample, few_shot_examples=examples)
        assert "P: 1+1" in prompt
        assert "P: 3+3" in prompt

    def test_dict_inputs(self):
        template = PromptTemplate(
            instruction="NLI task.",
            input_template="Premise: {premise}\nHypothesis: {hypothesis}",
        )
        sample = {"inputs": {"premise": "It rained.", "hypothesis": "The ground is wet."}}
        prompt = build_prompt(template, sample)
        assert "It rained." in prompt
        assert "The ground is wet." in prompt
