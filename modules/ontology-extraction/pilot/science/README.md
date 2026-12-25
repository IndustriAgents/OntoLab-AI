# Real scientific passages for schema-conditioned extraction

This is an experimental **machine-labeled** corpus workflow. The underlying data,
model responses and audit reports belong in a private directory. The human pilot
and its approval requirements remain separate. Use Python 3.12. Exclusions
require ijson, the score replay and ablations use the [RHF dependencies](../rhf/README.md).

## Preparation

1. Query the [PLOS search API](https://api.plos.org/solr/faq/) with
   `python harvest.py "$PUBLIC"`. This fetches bibliographic metadata and
   abstracts only. Use a separate public staging directory for new material.
   Use `reserve_topics.json` as a second argument for the other topic list.
   Preserve responses because the index changes. Confirm the paper's open
   license and check for notices using Europe PMC records. Retain the DOI,
   title, authors, publication date, license and modifications with the passage.
2. Build an exclusion-only index with `exclusions.py`. Arguments are the prior
   RHF run, a new screen directory, then JSONL files for the pilot registry,
   verification, property extraction, reliability development and transfer.
   This validates pinned inputs from DocRED, Re-DocRED, SciER and Text2KGBench
   against the earlier audit. Never send these reference texts to annotators.
3. `python prepare.py "$PUBLIC" "$SCREEN"` normalizes whitespace and markup and
   takes a deterministic contiguous window from each abstract. Compile
   `c++ -O3 -std=c++17 overlap.cpp -o "$WORK/overlap"`. Run
   `"$WORK/overlap" "$SCREEN/pool.txt" "$SCREEN/reference.txt" > "$SCREEN/matches"`.
   Every candidate is compared with the reference collection. Reject any shared
   normalized eight-word window or 60% overlap of distinct character five-grams
   relative to the smaller set. Reference lines under 40 normalized characters
   use only the phrase check. Normalize case, Unicode, numbers and punctuation.
4. Use `choose.py` with the run directory and Europe PMC metadata directory
   containing JSON arrays of DOI records. This balances topics before labeling.
   It rejects repeated documents, titles and similar abstracts. Select the next
   eligible records in the same fixed order as spares. For held-out topics run
   the same screen and use `holdout.py`. Never mix these additional sources
   with the training items. Raw topic search results alone are not labels.
5. Schemas in `schema.py` list subject type, directed verb phrase and object
   type. Send independent annotators only the original public excerpts and
   property lists using `annotation.txt`. `public_tasks.py` regenerates them
   directly from the public responses using a mapping of topic to DOI and
   anonymous task ID on standard input. No repository-local private material
   belongs in external requests. The scripts do not start remote models.
6. Have a third reviewer adjudicate differences and audit a sample of agreements.
   The vote directory contains tasks.json and per-topic files under
   claude-opus-5-6, claude-fable-5-2, queues and decisions. The reserve-annotations
   subdirectory has the same layout for spares. Every vote file maps anonymous
   IDs to arrays of subject, one-based property number and object, or null if
   unresolved. The queue's review object records IDs requiring adjudication.
   Run `python package.py "$RUN" "$VOTES" --write` then `python validate.py "$RUN"`.
   Unknown, non-verbatim and nested-only cases are excluded as whole items.
   Replacements favor the same topic and then follow frozen order. No target count
   or model accuracy enters replacement selection.

## Outputs and limits

Training rows contain plain text, a property dictionary and directed facts.
Coordinates are zero-based Unicode character positions with exclusive ends
in the normalized text. Evidence is the shortest sentence window covering an
endpoint pair. This mechanical window does not guarantee entailment. The
provenance file holds the source abstract and passage coordinates. Reference
texts, spares and unresolved votes are excluded from train.jsonl.

The linked targets file contains one R decision per passage, one H target per
property including absent properties, and one F target per supported property
and head, listing all tails. Join on item ID after splitting. Empty lists are
explicit negative labels. Add candidate negatives only from the training split
after auditing coverage. The older two-property RHF runner cannot consume
these variable schemas and must not silently truncate them.

`diagnose.py` replays the prior CPU experiment from its saved arrays, verifies
scores, counts retained gold facts and computes diagnostic fact-only cutoffs
while holding out one family at a time. `ablate.py` tests restoring names and
reversing entity letters on the same retired diagnostic. Neither script fits
model weights or supplies a production threshold. See [training plan](PLAN.md).

## Frozen scientific evaluation

See [AI auditing and frozen extraction](FROZEN.md) for the blind 100-item training
audit, double annotation and adjudication of the reserved passages, candidate span
coverage, directional evidence scoring and validation-only calibration. This path
uses no adapters and does not change the separate human study.

## Typed entity pairing and false-positive checks

[Structured verification](PAIRING.md) adds bounded typed recombination, GLiNER2
records, independent binary Qwen and Mistral judgments, calibrated rejection and
a source-bound JSON decoder. It includes a new eight-family scientific panel.
