# Typed pairing and structured verification

This is an offline, AI-reviewed experiment. It reuses the 75 validation passages from
the [frozen run](FROZEN.md). The earlier 96 test items are excluded. There are no
model weight updates. The previous calibrated GLiNER2 pipeline is the baseline.
The primary system adds typed pairs and scores each candidate with both frozen
language models. Compare exact end-to-end directed micro F1 and absolute false
positive counts on identical documents. Also compare the native pair pool with
the same two judges to isolate the effect of recombination.

## New scientific panel

Use the [PLOS and exclusion workflow](README.md) with `pair_topics.json`. Keep
all sources, models, submissions, run metadata and results in protected storage.
The pinned source directory contains the original pool, 24 spares, old validation
and test subsets, and the exclusion registry. Stage new public PLOS responses in
`holdout/` and Europe PMC results in `reserve-status/` as JSON arrays of records
with DOI, PMCID, open access, license, publication types and correction notices.

From the science directory, call `prepare.generate(staging/'holdout', corpus/'screen',
'pair_topics.json')` with pathlib paths. Use `prepare.dump` to write the resulting
list to the new run's `screen/pool.jsonl`. Write `exclusions.normalized(x['text'])`
plus a newline for each item to `screen/pool.txt`. Run the compiled overlap
checker against the pinned reference and save the result as `screen/matches`.
Run `python fresh_panel.py "$CORPUS" "$RUN" "$STAGING" "$EARLIER_STAGING"`.
The selection checks topic independence, article metadata, prior IDs and titles,
shared phrases, near duplicates and old split overlap. It takes 12 records in
hash order per eligible family. The evaluation pins the first eight eligible
families of this run. New families require a separate predeclared experiment.

Use `public_tasks.tasks` with `pair_schema.FRESH` as the property dictionary and
anonymous keys f000–f095 to reconstruct excerpts from the original public records.
Give independent Opus 5.6 and Fable 5.2 reviewers only the public text, properties
and `annotation.txt`. Alternate the order of the two answers for Astra 6.3.
Audit every passage, including both positive and negative agreements. Keep the
reference panel blind to predictions. Use the same vote layout as in the
[frozen procedure](FROZEN.md). Run `python pair_labels.py "$RUN" "$VOTES"`.
An unresolved item still gets a prediction but is excluded from reference metrics
and counted as unknown. Do not treat unknowns as empty answers.

## Staging and execution

Use the local Python and GGUF environments from the frozen run, with unchanged
weights. All paths passed to the example launcher must be absolute. Set ASSETS
to the previous frozen run and RUNTIME to the RHF runtime. Use a fresh RUN for
each experiment. Place `fresh.jsonl` and the reference files there as above.
Use the same 16 physical CPU cores or adapt affinity before freezing the method.

```bash
cp "$CORPUS/validation-reserved.jsonl" "$RUN/validation.jsonl"
cp "$ASSETS/validation-references.jsonl" "$ASSETS/models.sha256" "$RUN/"
cp "$ASSETS/freeze.json" "$RUN/previous.json"
(cd "$RUN" && sha256sum *-references.jsonl fresh-votes.jsonl fresh.jsonl validation.jsonl > data.sha256)
(cd "$RUNTIME" && sha256sum bridge.so libllama.so libggml*.so) > "$RUN/runtime.sha256"
sha256sum typed_spans.py pair_records.py pair_candidates.py pair_judge.py pair_schema.py span_model.py verifier.py spans.py package.py > "$RUN/proposals.sha256"
bash pair_run.sh "$RUN" "$ASSETS" "$RUNTIME" "$QWEN" "$MISTRAL" validation
bash pair_run.sh "$RUN" "$ASSETS" "$RUNTIME" "$QWEN" "$MISTRAL" fresh
```

The selection, proposal, judge and scoring scripts are separate so they can be
run in stages. In this experiment the proposal scripts were locked before running
blind candidate generation. The judges used the same saved candidates on both
arms. The calibration and scoring freeze precedes fresh judgment and scoring.
File checks catch accidental changes. They do not enforce access control.

## Method and diagnostics

- GLiNER2 proposes native relationships jointly and per property. A separate
  entity call extracts the subject and object types from the supplied schema.
  Each side can also reuse a native mention of the same role and property.
  Recombine disjoint mentions in the same or adjacent sentences. Rank by the
  geometric mean of role scores discounted by character distance and sentence
  boundaries. Retain all native candidates and at most two new pairs per property.
  GLiNER2's separate structured record view provides a support feature. Missing
  fields never become facts. The records arm is also scored independently.
- Qwen3-8B and Mistral-7B-Instruct-v0.2 see the full passage and one typed,
  directed claim per branch. Score Yes minus No at the first response token.
  Prefix and suffix are tokenized separately. Independent branches share
  prefix state and never generate entity names. The NLI model sees the
  shortest eligible evidence window and scores forward and reversed verbs.
  This contrast is suitable for the directed schemas here. It would require
  changes for symmetric properties.
- The calibration layer uses GLiNER2 relation strength, joint/single agreement,
  type confidence, structured record support and directional entailment.
  Add bounded Qwen and/or Mistral margins as specified by each arm. Fit a small
  nonnegative ridge logistic map on four validation families and predict the
  fifth. Select the pooled F1 cutoff retaining at least 60% of correct proposals
  in held-family predictions. Refit on all validation families. This floor
  covers only correct proposed triples on development data. It cannot guarantee
  recall on new families. The strict arm uses a minimum 0.20 cutoff. Confidence
  is exploratory because positive examples are sparse.
- Native and expanded pools are evaluated before filtering, with the calibration
  features alone, and with both judges. Single-judge variants use the expanded
  pool. The previous baseline replays the prior GLiNER2 calibration unchanged.
  Scores are conditional on candidates. Score precision, recall and F1 against
  the complete adjudicated fact sets. Report per-family scores, error categories,
  exact empties, boundary-relaxed F1 and paired family resampling intervals.
- The decoder suppresses lower-scored overlaps only for the same property and
  overlapping endpoints on both sides. One subject may have multiple distinct
  objects. The structured file has an ID, family, supplied property dictionary,
  status and facts. Each fact carries a candidate ID, verbatim endpoints, a
  property ID, quote, source offsets and a score. A rejected proposal is
  distinguishable from a passage with no candidates. Schema compliance and
  valid coordinates do not establish that the text entails a relationship.
