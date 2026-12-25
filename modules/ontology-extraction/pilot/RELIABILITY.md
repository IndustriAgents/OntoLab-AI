# Single-call reliability experiment

This optional experiment evaluates a local Qwen3-8B model before any training. It is separate from the human pilot. Replaying a passage after inspecting earlier scores is exploratory. Keep the articles, annotations, predictions and reports in private storage. Use new families for independent validation. No training script consumes these variants.

## Run locally

From the pilot directory, use Python 3.10+ and the local Ollama model required by [the pilot](README.md). Set `INPUT` to a pilot JSONL file and `PRIVATE` to a private output directory. Keep both outside the code checkout. Use separate files for each run. Each row supplies the original text, property definitions, domain and range. Only the text and schema enter the prompt.

```sh
python reliability.py run "$INPUT" "$PRIVATE/map.calls" --variant map
python reliability.py score "$INPUT" "$PRIVATE/map.calls" > "$PRIVATE/map.metrics.json"
python -B -m unittest test_reliability
```

The scorer can use the same input with a `facts` field added after annotation. Omit that field for unresolved items, including both members of any unresolved diagnostic pair. Preserve every item, the original order and property order. An empty array indicates a reviewed negative. Each scored diagnostic pair must have exactly two variants. Keep splits separate.

## Compare variants

| Variant | Response | Purpose |
|---|---|---|
| Baseline via `infer.py --mode single` | Flat facts and copied quotes | Original reference run |
| `flat` | Flat facts without quotes | Check the effect of removing quote generation |
| `map` | Required property keys, each with a list of subject and object pairs | Test explicit decisions and constrained structure together |
| `example` | Same map and an unrelated fictional example | Check the effect of one demonstration |

For example, `{"p1":[["B","X"]],"p2":[]}` represents one directed relation and one empty property. Each map property permits up to 16 pairs, including duplicates. Inspect `saturated` and check label counts against that limit. A property reaching the limit may have silently lost recall. The limit is experimental and may be unsuitable for dense documents. Ollama must support the nested response schema. The parser independently checks required keys, pair lengths, types and bounds. It rejects duplicate JSON keys. It accepts a different key order.

The runner uses the original model and decoding settings, with one full-schema call and the original token budget. Logs are append-only. A matching rerun can resume after interruption. Prompt, input, version, digest or variant changes prevent resuming. Each complete call is final, even if invalid. Inspect `all_calls` and `per_item` for failures. A completed command may contain failed model attempts. A transport error stops the run before that attempt is recorded.

## Interpretation

- Use `scored.before.micro` for strict directed triples. The pilot scorer deduplicates triples per item. Invalid calls contribute no predictions and cannot count as exact or correct empties. Retain predictions with missing endpoints in precision.
- The compact runner does not ask the model for evidence. It stores the shortest verbatim text window containing both endpoints when available. `locations` gives zero-based Python character offsets, exclusive end, and an ambiguity flag for repeated strings. Literal substring matching may find part of a word. When an endpoint is absent, its window is null and `e` is empty.
- `after` on compact outputs only checks endpoint occurrence. It cannot establish relation support or be compared to generated-quote accuracy. The compatibility field `e` is a locator for review. Do not treat it as verified evidence or use these records as labels.
- Report precision, recall, failed calls, missed positives, false positives on empty properties, generation cost, family-level uncertainty and diagnostic pairs alongside F1. Avoid choosing variants on a previously examined confirmation set.
