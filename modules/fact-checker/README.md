# Ontology fact checker

A small trained model that reads a passage and one possible fact, and answers yes or no: does the passage support it? It checks support in the text, not whether the fact is true in the world. This is research code.

The [full command](../extract-and-check/README.md) uses a checker trained on Qwen3-14B. The steps below are a separate experiment for given subjects that uses Qwen3-8B throughout:

1. Fixed templates turn each ontology property into questions. No model writes them.
2. An unchanged Qwen3-8B lists possible answers for a given subject. Wrong ones are expected.
3. The fact checker, a LoRA adapter on the same model, scores each one. Answers above a cut-off become facts.

For example, "Velm glacier, is located in, Norland" should be accepted and "Velm glacier, is located in, Sarn river" rejected.

## Try it without a model

From the repository root:

```sh
python3 scripts/workspace.py check fact-checker
python3 scripts/workspace.py demo fact-checker
```

The demo writes the prompts made from fictional passages. It shows no model quality.

## Train and run

This needs one CUDA GPU, the packages in `requirements.txt` and a local copy of Qwen3-8B. Run from this folder and write outputs outside the repository. The commands below use `$MODEL` and `$RUN` for those two folders.

```sh
python3 -B train.py $MODEL $RUN/train.jsonl $RUN/adapter --arm value --seed 0
python3 -B prepare.py $RUN/test.jsonl $RUN/cases.jsonl $RUN/answers.jsonl
python3 -B answers.py list $MODEL $RUN/cases.jsonl $RUN/lists.jsonl
python3 -B answers.py check $MODEL $RUN/cases.jsonl $RUN/lists.jsonl $RUN/checked.jsonl --adapter $RUN/adapter
python3 -B score.py $RUN/answers.jsonl $RUN/checked.jsonl
```

Passages follow `examples/passages.jsonl`. Use different ontologies for training and testing. `answers.py` never needs the answers file, so keep it off the GPU machine.

## Limits

- `prepare.py` and `answers.py list` need given subjects. To find whole facts without them, use [Extract and check](../extract-and-check/README.md).
- Training needs ontologies with at least two properties. Facts without another property, or with fewer than three possible wrong values, are skipped.
- Wrong training examples come from the labels by rule. A fact missing from the labels can be taught as wrong.
- Scoring counts two answers as equal when they share at least half of their words.

## Model files

Trained adapters, checkpoints and private training passages are not in this repository, and Git ignores weight files. Keep adapters in local storage or a model registry with their settings, base model version and SHA-256.
