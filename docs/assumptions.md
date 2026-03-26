# Assumptions and Limitations

## A1: No LLM Inference
We don't load or run actual language models. Evaluation functions accept pre-computed model outputs (log-probs or generated text) and compute metrics.

## A2: Synthetic Examples
All test data uses synthetic Russian-like examples in the paper's JSON format. Real datasets require access to the MERA data repository.

## A3: Metric Implementations
We implement standard metric formulas. For complex metrics (ruDetox joint score, USE grade norm), we follow the paper's description but note these may differ from the official scoring server.

## A4: Prompt Variants
We implement the prompt template system supporting multiple variants per task. The actual Russian-language prompt texts are represented by templates — real prompts require the official MERA repository.

## A5: Log-Likelihood Computation
The paper's LL formula sums per-token log-probs. Our implementation accepts pre-computed continuation log-probs and selects the highest-scoring option.
