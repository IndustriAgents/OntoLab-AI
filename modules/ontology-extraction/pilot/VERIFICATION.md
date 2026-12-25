# Verifying candidate relationships

This optional second stage uses the same local Qwen3-8B model as [compact extraction](RELIABILITY.md). It checks the existing candidates, selects supporting sentences and proposes conservative edits to entity names. It cannot find a relationship that the first stage never proposed. No training or benchmark lookup occurs.

## Run

Use the pilot directory with Python 3.10+ and Ollama. Keep inputs, responses, annotations and results outside this repository in private storage. Use a fresh directory per experiment. The input format is the same JSONL used by the single-call pilot.

```sh
python3 -B reliability.py run "$INPUT" "$PRIVATE/base.calls" --variant example
python3 -B verify_relations.py run "$INPUT" "$PRIVATE/base.calls" "$PRIVATE/verify.calls"
python3 -B verify_relations.py score "$LABELED" "$PRIVATE/base.calls" "$PRIVATE/verify.calls" > "$PRIVATE/comparison.json"
python3 -B -m unittest test_verify_relations
```

The score command works offline. The labeled file must preserve the order, text, schema and input metadata of the original file. Add only the `facts` field for resolved references. Omit it on an unresolved item. An empty list means the item has been checked and contains no matching facts. Using the original input as the labeled file produces predictions without performance estimates.

## What to inspect

Each item first receives the fixed compact prompt with one example. The verifier then examines up to six unique directed triples in one request. It reads the full passage as numbered sentence units and receives the definitions and types for the proposed properties. A constrained answer gives each candidate a support, reverse, unsupported or uncertain verdict. Each batch has a 1,024-token generation budget. A document with no candidates costs no additional calls.

| Output key | Meaning |
|---|---|
| `baseline` | All original predictions, with shortest endpoint windows for navigation |
| `support` | Supported candidates whose original endpoints appear at token boundaries in the selected evidence |
| `repair` | Supported candidates with eligible revised names or a valid original if the revision fails |
| `reasons` | Counts of decisions, accepted edits, invalid spans, rejected changes and fallbacks |
| `failed_batches` and `unverified_candidates` | Model or format failures and the number of candidates affected |

Use each arm's `scored.before.micro` for direct comparison. The `outputs` object maps item IDs to facts. Each verified fact contains the precise source substring in `e`. Calls in the verifier log retain proposed edits, sentence IDs, decisions, raw responses and timing. Exact scores deduplicate per document. The `all` and `scored` summaries count actual calls including verification. The secondary `after` check tests substring occurrence only. Do not equate that check with semantic support.

## Guardrails and limitations

- Select an inclusive interval of one to three consecutive sentence units. The code slices the original text at character offsets. Heuristic sentence boundaries may split abbreviations incorrectly or combine sentences. Wider evidence may be missed.
- Both mentions must occur in the same selected interval. Allowed entity changes are whole-token shortenings or extensions and explicit parenthesized aliases. Neither the property nor a literal value can be rewritten. A proposed reversal is never applied. These mechanical checks cannot prove that two names denote the same entity.
- A rejected edit falls back to the original only if its verdict was support and its original mentions and literal type pass validation. An invalid interval, reverse verdict or unsupported relationship supplies no fact. Recheck evidence with independent reviewers before treating a prediction as knowledge.
- A malformed batch supplies no predictions. Other valid batches on that item still count, but an incomplete item can never be exact or a correct empty. Transport failures interrupt the run. Resume with the same command and files. Only an incomplete trailing record can be discarded. Complete failed calls are final.
- Keep the raw baseline, inputs, prompts, versions, scoring code and evaluation labels frozen. The runner checks request hashes, model identity, baseline contents and saved outputs on resume and scoring. Keep pilot and benchmark families, documents and derivatives out of training. Human validation and independent test data remain necessary.

## Optional sentence windows without inference

```sh
python3 -B evidence_windows.py "$INPUT" "$PRIVATE/base.calls" > "$PRIVATE/sentence-windows.jsonl"
```

This separate diagnostic expands each original endpoint window to the enclosing sentence units using its saved offsets. It preserves all original candidate triples in order. Missing endpoints yield empty windows. These are unverified candidates for review, with no change to the verifier, inference settings or primary scores. A complete sentence can still lack the context needed to justify a claim.
