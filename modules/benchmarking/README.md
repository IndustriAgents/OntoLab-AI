# KG extraction benchmarks

Build the offline leaderboard and score six fictional cases from the OntoLab-AI root. Use Python 3.10+ and fresh output paths.

```sh
suite=modules/benchmarking
run="$(mktemp -d)"
python3 -B "$suite/build.py" "$run/leaderboard.html"
python3 -B "$suite/evaluate.py" --demo "$run/demo"
printf '%s\n' "$run"
```

Open `leaderboard.html` to search results or print the report. **Overnight** separates the 6,076-sentence test, its 464-sentence pilot and two unranked format diagnostics. These historical scores include the archived canonical-label prototype and four-pass systems. Evaluate the [OntoLab KG Extractor v1.0](../kg-extractor/README.md) separately.

Use the [Text2KGBench instructions](TEXT2KG.md) for the published evaluator. The exact-match protocol below uses different weighting and counts every predicted relation.

## OntoLab exact v1

Set D to a private directory outside the checkout. Create `$D/reference.jsonl` with one labeled case per line, a unique string ID and a family for resampling.

```json
{"id":"c01","family":"pumps","text":"Brin built pump K2.","schema":{"maker":{"definition":"was manufactured by","domain":"Pump","range":"Company"}},"facts":[{"s":"pump K2","p":"maker","o":"Brin"}]}
```

Give each system only its permitted inputs. Guided extraction receives the schema. Open extraction receives text and IDs. Keep reference labels separate. Set BASE and ADAPTER as in the [extractor guide](../kg-extractor/README.md).

```sh
python3 -B "$suite/evaluate.py" --prepare "$D/reference.jsonl" "$D/inputs"
python modules/kg-extractor/extract.py "$BASE" "$D/inputs/guided.jsonl" "$D/run" --adapter "$ADAPTER"
```

Create `$D/plan.json`. Paths resolve relative to the plan. The first run is the baseline. Add separate runs for other systems using `guided`, `open` or `mapped` access.

```json
{
  "dataset": "Equipment-v1",
  "split": "held-out",
  "reference": "reference.jsonl",
  "runs": [
    {"model":"OntoLab KG Extractor v1.0","method":"single-pass","access":"guided","predictions":"run/facts.jsonl"}
  ]
}
```

```sh
python3 -B "$suite/evaluate.py" --plan "$D/plan.json" "$D/report"
```

- Predictions need one row per reference ID with a list of `facts`. Each fact has string fields `s`, `p` and `o`. Optional status is `ok`, `abstain`, `timeout` or `error`. Abstentions and failures require empty lists. Errors and timeouts disable ranking.
- Exact matching deduplicates directed triples. Micro F1 pools all cases. Macro F1 averages families with positive reference support. Paired 95% intervals use 2,000 family resamples with seed zero. A single positive family has no interval.
- HTML uses percentages and percentage-point differences. CSV and JSON use fractions. To detect changed inputs, pin `reference_sha256` in the plan and `predictions_sha256` in each run using the reported digests.
- Keep inputs, plans, raw predictions, weights and logs private. Review labels and aggregate reports before sharing.

JSON and CSV also report passage exact match, invalid rate, recall on passages with at least two reference triples, and rates of valid empty replies and nonempty predictions on empty references. Failed replies on empty references count in neither numerator. A missing stratum has no rate.

## Maintain the leaderboard

Edit `results.json` only after checking the source, split, supervision, evaluation protocol and units. Keep comparable systems together, distinguish reruns from literature values, and retain source links and attribution. Record the review date, run `make check` and inspect the rebuilt report. On MINE-1, the cited baselines come from the LMKG comparison. Its code link belongs to KGGen.

The optional `python3 -B modules/benchmarking/discover.py` command needs network access. It searches arXiv, OpenAlex, Crossref and GitHub, then saves metadata and a separate leaderboard under `~/.local/share/ontolab-kg-watch/` or `--output DIR`. Check for failed feeds and duplicate versions. Discovery never changes the reviewed scores or executes downloaded code.
