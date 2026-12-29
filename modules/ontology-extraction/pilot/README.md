# Fact extraction pilot

Requires Python 3.10+; `python` below must be that version.

- [PROTOCOL.md](PROTOCOL.md): study and annotation protocol
- [Single-call reliability experiment](RELIABILITY.md) for compact extraction before training
- [Second-stage verification](VERIFICATION.md) for checking relationships, names and sentence evidence
- [Property-wise extraction](PROPERTY_PIPELINE.md) with automatic evidence selection and individual verification
- [ADJUDICATION.md](ADJUDICATION.md): resolving disagreements and freezing labels
- [TRAINING.md](TRAINING.md): QLoRA training
- [LoRA extractor and checker](lora/README.md): schema-change training data, topic folds and a second model that checks facts
- [Synthetic RHF feasibility study](rhf/README.md) with separate private inputs and CPU LoRA training
- [Real scientific passages and next training experiment](science/README.md)
- [AUTORE.md](AUTORE.md): AutoRE comparison, for future work only

## Data and storage

| Data | Split | Rows | Origin |
|---|---|---|---|
| `natural.jsonl` (generated) | `explore` | 30 (10 families of 3) | PLOS article passages, each with its source DOI |
| `natural.jsonl` (generated) | `confirm` | 30 (10 families of 3) | PLOS article passages, each with its source DOI |
| `pairs.jsonl` | `diagnostic` | 20 (10 pairs) | Original fiction, AI-authored |
| `machine.jsonl` | `machine` | 20 | Original fiction, AI-authored; never issued to annotators |

No family may be in both `explore` and `confirm`. Each DOI and each natural passage may be used
only once; passages that differ only in case or spacing count as the same.

**Keep generated data in a separate private folder** outside the AI repository.
This includes scientific passages, credits, packets, submissions, joined data,
predictions, scores and the registry. Keep the two fictional input fixtures
`pairs.jsonl` and `machine.jsonl` beside the pilot scripts.

## Sources and licenses

- **A recorded source is not a license review.** The DOI says where a passage came from.
  `assignments.py` checks only its format and that it is used once, never the article's license.
- **The license review is still pending.** A person must check each article's actual license and
  attribution before any passage is redistributed.
- **Credits travel separately.** Packets deliberately leave out sources and credits. Give
  `credits.json` to the human reviewers separately, before any redistribution, and keep it with
  the passages.
- **Packets are for local annotation assignments only.** Annotators must not pass them on.
- **Nothing here is approved for publication.**

## Commands

Run from this folder. `$PRIVATE` is your private data folder, which must already exist.

1. Fetch the natural passages. The family config must be beside `source.py`.
   This writes `natural.jsonl` and `credits.json`.

   ```sh
   python source.py "$PRIVATE/source"
   ```

2. Issue the packets. The output folder must be new or empty. Send each annotator only their own
   `A/` or `B/` folder, never `private/`.

   ```sh
   python assignments.py "$PRIVATE/source/natural.jsonl" "$PRIVATE/packets" --seed 42
   ```

   Each annotator gets 50 assignments:

   | Split | A | B | Items annotated by both |
   |---|---|---|---|
   | `explore` | 15 | 15 | 0 |
   | `confirm` | 25 | 25 | 20 |
   | `diagnostic` | 10 | 10 | 0 (each sees one variant of every pair) |

3. Annotators open `annotate.html`, answer every property and export their JSON file.
   **Unknown** always needs an explanation in the note; validation rejects it otherwise.

4. Validate each submission as it arrives. The command prints every error and exits with a
   nonzero status if there are any.

   ```sh
   python assignments.py validate "$PRIVATE/packets" "$PRIVATE/annotations_A.json"
   ```

5. Join both submissions. Nothing is written unless both are valid, and an existing file is never
   overwritten. The result has 80 items: 20 annotated twice and 60 once.

   ```sh
   python assignments.py validate "$PRIVATE/packets" "$PRIVATE/annotations_A.json" "$PRIVATE/annotations_B.json" --join "$PRIVATE/joined.jsonl"
   ```

6. Measure agreement on the 20 items annotated twice, before adjudicating.

   ```sh
   python agreement.py "$PRIVATE/joined.jsonl"
   ```

7. Adjudicate. `prepare` writes a review file, which a person completes as described in
   [ADJUDICATION.md](ADJUDICATION.md).

   ```sh
   python adjudicate.py prepare "$PRIVATE/joined.jsonl" "$PRIVATE/review.json"
   ```

   Save the completed review as `review.completed.json`, then freeze it. This writes one JSONL file
   per split. It removes items still marked unknown, along with the other item of their pair;
   report how many were removed.

   ```sh
   python adjudicate.py freeze "$PRIVATE/joined.jsonl" "$PRIVATE/review.completed.json" "$PRIVATE/frozen"
   ```

8. Run inference on a frozen split file, one mode at a time, then score each output and compare the
   three. This needs a local Ollama with Qwen3:8b already downloaded. Finish exploration and freeze
   the prompts, settings and code before the single confirmation run.

   ```sh
   python infer.py INPUT.jsonl SINGLE.jsonl --mode single
   python infer.py INPUT.jsonl REPEATED.jsonl --mode repeated
   python infer.py INPUT.jsonl GROUPED.jsonl --mode grouped
   python score.py INPUT.jsonl SINGLE.jsonl
   python compare.py INPUT.jsonl SINGLE.jsonl REPEATED.jsonl GROUPED.jsonl
   ```

   The uppercase names are placeholders; keep the real files in `$PRIVATE`.

9. Build the partial registry of reserved pilot items. It never overwrites an existing file.

   ```sh
   python reserve.py "$PRIVATE/source/natural.jsonl" "$PRIVATE/registry.pilot.jsonl"
   ```

### Replay the machine pilot

This reruns the 20 fictional, AI-labeled rows with the same local Ollama model. It needs no human
annotations. It checks feasibility only: do not pool it with human data or tune to these rows.

```sh
python infer.py machine.jsonl "$PRIVATE/machine.single.jsonl" --mode single
python infer.py machine.jsonl "$PRIVATE/machine.repeated.jsonl" --mode repeated
python infer.py machine.jsonl "$PRIVATE/machine.grouped.jsonl" --mode grouped
python score.py machine.jsonl "$PRIVATE/machine.single.jsonl"
python compare.py machine.jsonl "$PRIVATE/machine.single.jsonl" "$PRIVATE/machine.repeated.jsonl" "$PRIVATE/machine.grouped.jsonl"
```

## Tests

Run all tests from this folder, with `agreement.py` and `pairs.jsonl` beside the scripts:

```sh
python -m unittest
```

The assignment tests work offline on synthetic items and do not need `$PRIVATE`. They write only to
a temporary folder here, which is removed afterwards.

## Before any training

The registry from `reserve.py` is **partial and not sufficient**: it covers only the 100 pilot rows.
First add every benchmark, validation and sealed item. Keep all pilot and benchmark sources and
their near relatives out of training, and get explicit human approval of the completed registry and
the training rows. See [TRAINING.md](TRAINING.md#before-training).

Registry sources are bare lowercase DOIs (`10.1371/...`), or `synthetic:...` for fictional rows.
Training compares sources as plain strings, so write DOIs in the review manifest the same way,
without `https://doi.org/` or `doi:`.
