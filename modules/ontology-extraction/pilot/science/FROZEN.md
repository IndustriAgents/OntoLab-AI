# AI auditing and frozen scientific extraction

Use an isolated private run directory. The extraction programs take the screened,
unlabeled PLOS passages from the [preparation procedure](README.md). Only the
scorer and audit scripts consume reference votes. Do not copy model files, logs,
paper text or labels into the repository.

## Reference workflow

1. Freeze the 13 four-property schemas in `evaluation_schema.py` before labeling.
   Reconstruct excerpts from the public staging responses by DOI as described
   in `public_tasks.py`, substituting `PROPERTIES` for the training schemas.
   Assign anonymous keys e000–e074 to validation and e075–e170 to test in
   reserved file order. Verify against the screened rows locally. Only public
   passages and their schemas belong in model requests.
2. Collect independent Opus 5.6 and Fable 5.2 answers using `annotation.txt`.
   Give Astra 6.3 the text, schema and both votes in alternating order without
   extractor predictions. Review every item, including agreed empties. Use
   `tasks.json` and family JSON files in `claude-opus-5-6`, `claude-fable-5-2`
   and `decisions`. A null judgment blocks scoring. Keep every item in its split.
3. For the training audit use only the 100 selected public excerpts and schemas,
   with keys a000–a099 in existing assignment order. Save `audit/tasks.json`
   and the blind Astra answers in `audit/answers.json`. This is a separate AI
   review. The previous adjudicator and blind audit use the same model family.
4. Run from this directory. The three arguments identify the screened corpus,
   the vote directory and a fresh run directory. All three are private.

```bash
for split in audit validation test; do
  python ai_review.py "$CORPUS" "$VOTES" "$RUN" "$split" > "$RUN/$split-review.log"
done
(cd "$CORPUS" && sha256sum train.jsonl test-reserved.jsonl validation-reserved.jsonl) > "$RUN/inputs.sha256"
(cd "$RUN" && sha256sum validation-references.jsonl test-references.jsonl *-votes.jsonl > references.sha256)
```

Keep test references and statistics sealed until calibration is frozen. The audit
writes an exclusion list and a filtered training copy. Its labels are machine
judgments, with no human approval. Neither version trains a model in this run.

## Local frozen inference

Use Python 3.12 with CPU torch 2.8.0, transformers 4.57.6, gliner2 2.2.2,
tokenizers 0.22.2, onnxruntime 1.32.0 and numpy 2.5.5. Use the same frozen
Qwen3-8B and Mistral-7B-Instruct-v0.2 GGUFs as the [RHF run](../rhf/README.md).
Use llama.cpp b6500 headers and matching shared libraries. Stage the tokenizer,
configuration and safetensors from
[GLiNER2](https://huggingface.co/fastino/gliner2-base-v1/tree/f9634218e53580c56edf0de97ca1a7d3f1c2354e)
under `gliner/`, including encoder_config. Put config.json, tokenizer.json and
the full precision onnx/model.onnx from
[the NLI cross-encoder](https://huggingface.co/cross-encoder/nli-deberta-v3-small/tree/fa2804872c3b4bd748f38c0185cc85775361e735)
under `nli/` with the ONNX file directly under that directory. These pretrained
models may have seen public papers. Exclusion checks only cover the specified
corpus and benchmark manifests.

```bash
export LD_LIBRARY_PATH="$LIBS"
g++ -O3 -std=c++17 -fPIC -shared copy.cpp -I"$LLAMA/include" -I"$LLAMA/ggml/include" -L"$LIBS" -lllama -o "$RUN/copy.so"
(
  cd "$RUN" || exit 1
  sha256sum nli/{model.onnx,config.json,tokenizer.json} gliner/{model.safetensors,tokenizer.json,config.json,encoder_config/config.json}
  sha256sum "$QWEN" | awk '{print $1"  qwen3-8b.gguf"}'
  sha256sum "$MISTRAL" | awk '{print $1"  mistral-base.gguf"}'
) > "$RUN/models.sha256"
bash frozen.sh "$CORPUS" "$RUN" "$QWEN" "$MISTRAL" validation
(cd "$RUN" && sha256sum freeze.json > freeze.sha256)
(cd "$RUN" && sha256sum -c freeze.sha256) && bash frozen.sh "$CORPUS" "$RUN" "$QWEN" "$MISTRAL" test
```

The example launcher uses 16 physical CPU cores. Run in a fresh directory per
experiment. Batches hold up to 12 isolated prompts, each with a 416-token input
limit and a 96-token greedy completion. Record truncations. The plain Qwen
prompt is a validation diagnostic. Compare Qwen with one fictional JSON
example, Mistral with delimited triples, GLiNER2 with joint and per-property
queries, and their deduplicated union. The prompt formats differ, so this is a
pipeline comparison. No task-specific weights or gold mentions enter inference.

## What to read

- The lexical index enumerates overlapping phrases of up to 12 tokens. Report
  its search cost and coverage separately from names actually emitted. The
  aligner prefers exact source strings and permits unambiguous case or hyphen
  variants. Expand initialisms only with an explicit unambiguous long form.
  Require two disjoint spans within the same or adjacent sentences. The
  mechanically selected evidence can still miss the supporting context.
- Score the directed assertion and its reversal using the evidence excerpt.
  Take the maximum entailment log odds across alternative verbs for each
  direction. These scores ignore domain and range and can be overconfident.
  The calibrated target is exact AI-reference triple membership conditional
  on a proposal. It cannot represent missing facts.
- For each system fit a regularized logistic map with nonnegative slopes for
  forward support, negative reverse support and, when available, span
  confidence and multiple views. Hold out each validation family in turn.
  If any fitting fold has fewer than five correct or five incorrect proposals,
  keep all proposals and report a smoothed prevalence only. Otherwise choose
  the best pooled cross-fold micro F1 cutoff retaining at least 85% of correct
  proposals. This retention target is an experimental choice. Select the
  primary system on those same validation scores and refit on all 75.
- `freeze.json` records folds, weights, priors, cutoffs, primary system and
  hashes. Validation metrics computed after refitting are in-sample. The
  held-out test is the independent comparison. Report Brier score against a
  constant validation prior and raw entailment, precision, recall and exact
  directed F1. A fixed 0.25 view is exploratory. The paired 95% resampling
  interval uses 10,000 whole-family draws with seed 42. Eight families are few.
- The relaxed diagnostic requires a matching predicate, direction and
  contiguous containment of at least half the tokens of each endpoint, with
  one-to-one matching. It is never used for system selection. Exact F1 retains
  all missing facts, including those lost to malformed outputs. Failed
  extractions do not earn credit for matching an empty reference.

## Resolving training disagreements

Use public staging copies of the original annotations and blind audit only.
Give each of three AI reviewers the passage, schema and the two anonymous
alternatives in varying order. Allow a new answer or an explicit unknown.
Save each request as `opus.txt`, `fable.txt` or `astra.txt` with its final line
containing a list of [key, text, properties, alternative A, alternative B] rows.
Store the response mapping with the matching .json filename. Run
`python panel_review.py "$CORPUS" "$RUN" "$PANEL"`. It checks alignment, validates
source spans and requires at least two matching complete sets to restore an
item. Unknowns stay excluded. Use `train-panel.jsonl` with `targets-panel.jsonl`
for future experiments. Keep the 100-item blind audit metrics separate from
the subsequent panel decisions. These reviewers share model lineages with the
original labeling team, so a majority can still be wrong.

### Maintaining the original training count

For unresolved items, use `replenish.py` with the screened corpus, run directory
and a private directory of reviewed reserve votes. Allocate unused same-family
items first, then the earliest remaining spare. Keep the order independent of
labels. Have a blind reviewer annotate these replacements and submit any
disputes to the same three-reviewer process. Supply `tasks.json` as a mapping
from reserve key to [properties, passage], `answers.json` as blind answers and
one file per panelist with the same keys for disputed items. Run
`python replenish.py "$CORPUS" "$RUN" "$SPARES"`. The validated 500-item option
is in `revised500/`. It includes the replacement history, provenance, targets,
and reference-screen checks. To verify again use
`python validate.py "$RUN/revised500" "$CORPUS"`. The original exclusions,
validation data and test data remain in the screened corpus.
