# Ontology fact checker

A small trained model that reads a passage and one possible fact, and answers yes or no: does the passage support it? It checks support in the text, not whether the fact is true in the world. This is research code.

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
python3 -B extract.py list $MODEL $RUN/cases.jsonl $RUN/lists.jsonl
python3 -B extract.py check $MODEL $RUN/cases.jsonl $RUN/lists.jsonl $RUN/checked.jsonl --adapter $RUN/adapter
python3 -B score.py $RUN/answers.jsonl $RUN/checked.jsonl
```

Passages follow `examples/passages.jsonl`. Use different ontologies for training and testing. `extract.py` never needs the answers file, so keep it off the GPU machine.

## Extract and check in one run

`pipeline.py` needs no given subjects. The [LoRA extractor](../ontology-extraction/pilot/lora/README.md) proposes whole facts and the checker decides which stay.

1. The extractor answers four times per passage: once plainly and three times sampled.
2. Equal facts are counted. A fact has one vote per answer that holds it.
3. The checker scores each fact. With several adapters the scores are averaged.
4. A fixed rule decides, and repeated facts are joined. A person should review the result.

```sh
python3 -B pipeline.py $EXTRACTOR $CHECKER $RUN/passages.jsonl $RUN/new \
  --extractor-adapter $RUN/extractor --checker-adapter $RUN/checker0 $RUN/checker1
```

`$EXTRACTOR` is a local copy of Qwen3-8B and `$CHECKER` of Qwen3-14B. Passages need `id`, `text` and `schema`. The result is `facts.jsonl` in the new folder. `--rule strict` keeps fewer facts, with fewer wrong ones.

Results on 133 passages from 25 topics that were not used for training, averaged over five extractors (percent):

| | Precision | Recall | F1 |
| --- | ---: | ---: | ---: |
| Asked once | 51.9 | 49.3 | 50.5 |
| In at least 3 of 5 answers | 58.6 | 47.8 | 52.6 |
| Pipeline, main rule | 55.8 | 60.1 | 57.8 |
| Pipeline, strict rule | 63.9 | 54.8 | 59.0 |

A fifth answer added only 0.2 points to the main rule. Three answers scored 1.2 points less than five, two 1.8 less and one 5.2 less.

Read these with care:

- These passages were used many times during development. No unused test set has confirmed the numbers.
- AI models made and judged the answer key, partly from the outputs of these systems. On an older key made without them, the main rule was only slightly ahead of voting (45.1 against 43.6), and more than two answers gave no steady gain.
- The rules in `pipeline.py` belong to four answers and one pair of 14B adapters. Another checker needs its own cut-off, chosen on training topics.
- Those adapters also learned from judged mistakes. That private training data and its script are not included, so `train.py` alone does not reproduce them.
- The selection code gives the same accepted facts as the original experiment. The whole command has only been run with stand-ins for the models, not yet on a GPU.

## Limits

- `prepare.py` and `extract.py list` need given subjects. `pipeline.py` does not.
- Wrong training examples come from the labels by rule. A fact missing from the labels can be taught as wrong.
- Scoring counts two answers as equal when they share at least half of their words.

## Model files

Trained adapters, checkpoints and private training passages are not in this repository, and Git ignores weight files. Keep adapters in local storage or a model registry with their settings, base model version and SHA-256.
