# Property-wise extraction with automatic evidence selection

This optional offline experiment asks local Qwen3-8B to extract one property per call. Code finds complete sentences for each candidate and the model checks the relation against those sentences. The pipeline does not train a model or change the application.

## Commands

Use the pilot directory with Python 3.10+ and the local Ollama model from [compact extraction](RELIABILITY.md). Set `INPUT` to an unlabeled pilot JSONL file and `PRIVATE` to a new private output directory outside this checkout. `LABELED` must preserve the order, text, schema and metadata of `INPUT`, adding `facts` only for resolved items. To obtain predictions without reference scores, set `LABELED` to `INPUT`.

```sh
python3 -B property_pipeline.py extract "$INPUT" "$PRIVATE/property.calls"
python3 -B property_pipeline.py verify "$INPUT" "$PRIVATE/property.calls" "$PRIVATE/auto.calls"
python3 -B property_pipeline.py score "$LABELED" "$PRIVATE/property.calls" "$PRIVATE/auto.calls" > "$PRIVATE/results.json"
python3 -B -m unittest test_property_pipeline
```

For a paired comparison, run the [previous pipeline](VERIFICATION.md) on the same input. Pass `--joint "$PRIVATE/base.calls"` to **both** the verify and score commands from the start. Use separate automatic verification logs for runs with and without a control. The joint input must be the frozen compact `example` variant. The previous sentence-ID verifier has its own output file.

A repeated command resumes a matching incomplete log, preserving completed failures. Use new paths if prompts, versions, input, property order or model change. Transport errors stop the run. Scoring replays the saved responses without calling Ollama. Keep all logs, records and reports private.

## How to read the output

Each entry under `arms` contains per-item outputs and scores. The `property` prefix denotes independent extraction. The optional `joint` prefix denotes one extraction call for the whole schema. Both sets use the same automatic evidence algorithm.

| Suffix | Output |
|---|---|
| `raw` | All parsed candidates, including unsupported or unlocated ones |
| `support` | Candidates explicitly supported by the verifier, with unchanged names |
| `repair` | Supported candidates with source-attested name selections |

Use `scored.before.micro` for exact directed triple precision, recall and F1. The scorer removes duplicate triples. `after` only checks endpoint substrings. It cannot establish that the text supports the claim. Inspect `audit` for individual windows, alternative sentence intervals, verdicts and excluded candidates. A review queue should include unlocated or uncertain candidates and failed attempts. Absence of a verified result is not proof of absence.

## Budgets and safeguards

- Each call receives the complete passage and one property, its domain, range and definition. The 2,048 output tokens per item are divided across the properties. The first properties take any remainder. Every property may be empty and each permits at most 16 pairs. A large schema can leave too few tokens per call. Input tokens and elapsed time can grow substantially.
- The selector finds both endpoints at whole-token boundaries using exact spelling. It gathers minimal covers of up to three consecutive sentence units, includes one preceding sentence where available, and returns a single contiguous excerpt spanning all such covers. Distant mentions fall back to the full passage. Repeated mentions may therefore produce long or ambiguous excerpts. Offsets are zero-based, end-exclusive character positions. Sentence IDs are one-based.
- A missing endpoint is recorded as `unlocated` and receives no verifier call. For each distinct located candidate, the verifier has 128 additional output tokens. It sees only that claim, its definition, the selected text and the indexed name options. A supported verdict can remove a leading article or trailing parenthetical, or pick an explicit acronym. Literal values are never rewritten. Reversed claims are flagged without swapping endpoints.
- The verifier cannot add a missing entity pair. Alias boundaries, numeric punctuation and references spanning sentences still need review. Named options and complete sentences provide evidence for inspection. They do not prove that the endpoints are the same entity or that the relation holds.
- When comparing joint and independent extraction, identical item and triple combinations share a single verification call. The per-arm cost reflects the calls needed for that arm alone. Use `unique_verifier_calls` for the actual shared count. Invalid calls contribute no predictions. Valid sibling calls still count, and incomplete items cannot be exact matches or correct empties.
