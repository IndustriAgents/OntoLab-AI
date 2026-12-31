# LoRA extractor and checker

Trains Qwen3-8B to extract facts for a schema it has not seen, and a second Qwen3-8B adapter that
checks each proposed fact. Experimental: no weights, passages, labels or results are included, and
nothing here makes a performance claim.

| File | Purpose |
|---|---|
| `labelling.txt`, `labelling.schema.json` | Instructions and output format for AI labelling |
| `make_train.py`, `schema_edits.py` | Training examples, with rule-made schema changes |
| `folds.py` | Split by topic for the checker |
| `train.py` | LoRA training, for either model |
| `predict.py`, `sample.py` | One answer, or one plus eight sampled answers |
| `checker.py`, `score_yes.py` | Checker questions, their scores, the final selection and voting |
| `relaxed.py` | Exact and relaxed scores, with intervals over topics |

## Data

One JSON object per line. `family` is the topic. Subjects and objects are copied from the text.

```json
{"id":"a1","family":"pumps","text":"Orvex built pump T4.","schema":{"p1":{"definition":"was built by","domain":"Pump","range":"Company"}},"facts":[{"s":"pump T4","p":"p1","o":"Orvex"}]}
```

Keep data and outputs outside the repository. Never train on evaluation passages or their topics;
these scripts do not check that. See [TRAINING.md](../TRAINING.md#before-training).

## Extractor

Only `train.py`, `predict.py`, `sample.py` and `score_yes.py` need a GPU (32 GB for training) and
`pip install -r requirements.txt`. `$MODEL` is a local copy of `Qwen/Qwen3-8B`; `$D` is a private folder.

```sh
python make_train.py $D/labelled.jsonl $D/edits.train.jsonl
python train.py $MODEL $D/edits.train.jsonl $D/extractor --seed 0
python predict.py $MODEL $D/dev.input.jsonl $D/dev.pred.jsonl --adapter $D/extractor/epoch1
python relaxed.py $D/dev.jsonl $D/dev.pred.jsonl
```

Seeds differ a lot. Compare recipes over at least three.

## Checker

1. Run `python folds.py $D/labelled.jsonl $D/folds`. For each group (`calibration`, `fold0` to
   `fold3`), run `make_train.py` and `train.py` on its `.train.jsonl`, then `sample.py` on its
   `.input.jsonl`. The commands below expect the answers in `$D/folds/NAME.samples.jsonl`.
2. Train the checker on the folds, with two epochs:

   ```sh
   F=$D/folds
   python checker.py train $D/check.train.jsonl $F/fold0.key.jsonl $F/fold0.samples.jsonl \
     $F/fold1.key.jsonl $F/fold1.samples.jsonl $F/fold2.key.jsonl $F/fold2.samples.jsonl \
     $F/fold3.key.jsonl $F/fold3.samples.jsonl
   python train.py $MODEL $D/check.train.jsonl $D/checker --epochs 2
   ```

3. Fit the blend of checker score and answer count on the calibration topics only:

   ```sh
   python checker.py ask $F/calibration.input.jsonl $F/calibration.samples.jsonl $D/cal.ask.jsonl
   python score_yes.py $MODEL $D/cal.ask.jsonl $D/cal.scores.jsonl --adapter $D/checker/epoch2
   python checker.py fit $F/calibration.key.jsonl $F/calibration.samples.jsonl $D/cal.scores.jsonl $D/blend.json
   ```

4. Apply it to new passages:

   ```sh
   python sample.py $MODEL $D/dev.input.jsonl $D/dev.samples.jsonl --adapter $D/extractor/epoch1
   python checker.py ask $D/dev.input.jsonl $D/dev.samples.jsonl $D/dev.ask.jsonl
   python score_yes.py $MODEL $D/dev.ask.jsonl $D/dev.scores.jsonl --adapter $D/checker/epoch2
   python checker.py apply $D/dev.samples.jsonl $D/dev.scores.jsonl $D/blend.json $D/dev.checked.jsonl
   ```

`folds.py` is a simplified version of the original split, which also shortened the fold training
sets and varied the definitions of the held-out passages.

To use this extractor with the separate fact checker and a fixed rule in one command, see
[Extract and check in one run](../../../fact-checker/README.md#extract-and-check-in-one-run).

## Tests

Run `python -m unittest test_lora` from the parent folder. It uses fictional passages and needs no GPU.
The GPU scripts were tidied after the training runs. They were compared with the originals on a tiny
random model on the CPU, but have not been run on a GPU since.
