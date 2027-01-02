# Text2KGBench evaluation

Use the [authors' repository](https://github.com/cenguix/Text2KGBench/tree/50a3d255371b8817cdff70fd88459ac82b339cfe) at revision `50a3d255371b8817cdff70fd88459ac82b339cfe`. Keep third-party test data and artifacts outside Git. Respect the upstream notices on TekGen and WebNLG. Check the original [paper](https://arxiv.org/abs/2308.02357) for the published evaluation setting.

Use Python 3.11 for the reference scorer with nltk==3.9.2 and punkt_tab installed. Set SOURCE to a checkout of the pinned upstream code, WORK to a fresh local experiment directory and run from OntoLab-AI. The tool checks the original evaluator digest before running it.

```sh
tool=modules/benchmarking/text2kg.py
python -B "$tool" "$SOURCE" "$WORK/input" --prepare
python -B "$tool" "$SOURCE" "$WORK/vicuna" --baseline Vicuna-13B
python -B "$tool" "$SOURCE" "$WORK/alpaca" --baseline Alpaca-LoRA-13B
```

Preparation reads the 19 WebNLG and 10 TekGen test and ontology files only. It assigns compact keys in relation order, splits camel-case labels for descriptions and preserves distinct signatures. Concept IDs resolve to labels when available. Missing type values default to Thing. Number, Date and Year map to decimal, date and integer. No ground-truth property is injected.

## Score the single-pass extractor

Set BASE to the local Qwen3-8B directory and ADAPTER to the v1.0 rank-16 adapter. This produces a new run with verbatim endpoints. Use only the prepared JSONL inputs for inference.

```sh
for set in dbpedia_webnlg wikidata_tekgen; do
  python -B modules/kg-extractor/extract.py "$BASE" "$WORK/input/$set.jsonl" \
    "$WORK/runs/$set" --adapter "$ADAPTER"
done
python -B "$tool" "$SOURCE" "$WORK/scores" --pipeline "$WORK/runs"
```

Each split needs input.jsonl and facts.jsonl. The scorer checks the passages, schemas and ID coverage. Keep invalid generations as empty predictions with error status. Counts appear in failed_cases. The benchmark retains those cases in the denominator. The separate OntoLab exact protocol disables ranking for failed runs.

The full test covers 2,014 WebNLG and 4,062 TekGen sentences. Use the original published ontology weighting, including the repeated University entry in WebNLG. The summary also gives each ontology equal weight for sensitivity analysis. Compute the cross-dataset mean from unrounded dataset scores. The reference evaluator rounds its summaries and filters out relations absent from each reference sentence. Use the saved triples to calculate unfiltered F1 separately.

## Archived runs

The archived canonical-label prototype was trained on the target ontology families. The 53.11 result uses its canonical labels directly. The four-pass, checker, voting, example retrieval and training-derived formatting experiments have separate rows in the historical leaderboard. Their scripts are in the pre-v1 archive. To score an archived submission use its final facts, matching inputs and original failure flags. The old replay and label-formatting flags are retired.
