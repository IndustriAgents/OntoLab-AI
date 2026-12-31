# Extract and check

One command that turns passages into facts. The [extractor](../ontology-extraction/extractor/README.md) proposes whole facts and the [fact checker](../fact-checker/README.md) scores them. A fixed rule decides which stay. This is research code, and **the complete command has not been run on a GPU yet**.

1. The extractor answers four times per passage: once plainly and three times sampled.
2. Equal facts are counted. A fact has one vote per answer that holds it.
3. The checker scores each fact. With several adapters the scores are averaged.
4. A fixed rule decides, and repeated facts are joined. A person should review the result.

```sh
python3 -B pipeline.py $EXTRACTOR $CHECKER $RUN/passages.jsonl $RUN/new \
  --extractor-adapter $RUN/extractor/epoch1 --checker-adapter $RUN/checker0 $RUN/checker1
```

Run it from this folder. It needs one CUDA GPU and the packages in both modules' `requirements.txt`. `$EXTRACTOR` is a local copy of Qwen3-8B and `$CHECKER` of Qwen3-14B. Passages need a unique `id`, a `text` and a `schema`, as in the [extractor's example](../ontology-extraction/extractor/README.md#data); `family` and `facts` are not needed. The offline demo in `ontology-extraction/examples` uses another format.

The new folder holds `facts.jsonl`: one line per passage, each fact with its subject `s`, property `p`, object `o`, `votes` and checker `score`. `--rule strict` keeps fewer facts: precision rose from 55.8 to 63.9 percent and recall fell from 60.1 to 54.8.

## Results

From the original experiment, not from this command: 133 passages from 25 topics that were not used for training, averaged over five extractors, in percent. A fact counts as right when its property matches and its subject and object each share at least half of their words with the key.

| | Precision | Recall | F1 |
| --- | ---: | ---: | ---: |
| Asked once | 51.9 | 49.3 | 50.5 |
| In at least 3 of 5 answers | 58.6 | 47.8 | 52.6 |
| Pipeline, main rule | 55.8 | 60.1 | 57.8 |
| Pipeline, strict rule | 63.9 | 54.8 | 59.0 |

F1 of the main rule with other numbers of answers, against five: 0.2 points less with four, 1.2 with three, 1.8 with two and 5.2 with one.

Read these with care:

- These passages were used many times during development. No unused test set has confirmed the numbers.
- AI models made and judged the answer key, partly from the outputs of these systems. On an older key made without them, the main rule was only slightly ahead of voting (45.1 against 43.6), and more than two answers gave no steady gain.
- The rules in `pipeline.py` belong to four answers and one pair of 14B adapters. Another checker needs its own cut-off, chosen on training topics.
- Those adapters also learned from judged mistakes. That private training data and its script are not included, so the training script alone does not reproduce them.
- The selection code gives the same accepted facts as the original experiment.

## Tests

Run `python3 -B -m unittest test_pipeline` from this folder. It loads no model.
