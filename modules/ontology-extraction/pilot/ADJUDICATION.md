# Adjudication

Run `agreement.py` first: it measures agreement before adjudication.

    python adjudicate.py prepare joined.jsonl review.json
    # the reviewer fills in a copy, completed.json
    python adjudicate.py freeze joined.jsonl completed.json gold
    python -m unittest test_adjudicate

Send the reviewer only `review.json`. Keep `joined.jsonl` private and unchanged: task codes are
hashes keyed by its exact bytes, and `freeze` needs it to link tasks back to items.

## For the reviewer

Every task needs a decision, including those where the views agree or there is only one view.
Edit only `final` and `reasons`:

- `final.decisions`: replace each `null` with `"facts"`, `"empty"` (nothing stated) or `"unknown"`.
- `final.facts`: a list of `{"s": ..., "p": ..., "o": ..., "e": ...}`. Copy text exactly; the quote
  `e` must contain both `s` and `o`. You may copy facts from a view or write new ones.
- `final.note`: required if any decision is `"unknown"`.
- `reasons`: required for each property where `final` differs from any view. If the views differ
  (see `views_differ_on`), that is always the case.

Decide from the passage and definition alone. If you cannot decide, use `"unknown"`; do not guess.

## Frozen output

- `explore.jsonl`, `confirm.jsonl`, `diagnostic.jsonl`: input for `infer.py` and `score.py`.
  `facts: []` means a reviewer confirmed that nothing is stated.
- An item with any `"unknown"` property is left out entirely. If it is in a pair, both variants are.
- `manifest.json`: file hashes and, per split, `items` = `scored` + `unresolved_unknown` +
  `excluded_with_pair`. Report the last two alongside the scores. It is written last, so a folder
  without it is incomplete: delete it and freeze again.

## Limits

- Views are compared on decisions and exact (s, p, o). Differences only in the evidence quote are
  visible to the reviewer but need no reason, as they do not affect gold triples.
- Annotators' notes are hidden, including their explanations of `"unknown"`.
- Two views reveal that an item was annotated twice, and two tasks with the same passage reveal a
  diagnostic pair. Annotators may recognise their own answers, so use a third person as reviewer.
