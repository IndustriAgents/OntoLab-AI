# Extractor

Trains Qwen3-8B with LoRA to extract facts for a schema it has not seen. Experimental: no weights, passages or labels are included.

| File | Purpose |
|---|---|
| `labelling.txt`, `labelling.schema.json` | Instructions and output format for AI labelling |
| `make_train.py`, `schema_edits.py` | Training examples, with rule-made schema changes |
| `train.py` | LoRA training |
| `predict.py`, `sample.py` | One answer, or one plus several sampled answers |
| `generate.py`, `rows.py`, `prompt_format.py` | Shared model loading, data format, prompt and reply parser |
| `score.py` | Exact and relaxed scores, with intervals over topics |

## Data

One JSON object per line. `family` is the topic. Subjects and objects are copied from the text.

```json
{"id":"a1","family":"pumps","text":"Orvex built pump T4.","schema":{"p1":{"definition":"was built by","domain":"Pump","range":"Company"}},"facts":[{"s":"pump T4","p":"p1","o":"Orvex"}]}
```

AI labelling returns `n`, the number of the schema line, in place of `p`. Replace it with the key of the property at that position in the schema and add the text, schema and topic before training.

Keep data and outputs outside the repository. Never train on evaluation passages or their topics. That includes paraphrases, translations and other passages from the same source. These scripts do not check it.

## Train and score

Only `train.py`, `predict.py` and `sample.py` need a GPU (32 GB for training) and `pip install -r requirements.txt`. `$MODEL` is a local copy of `Qwen/Qwen3-8B`; `$D` is a private folder.

```sh
python make_train.py $D/labelled.jsonl $D/edits.train.jsonl
python train.py $MODEL $D/edits.train.jsonl $D/extractor --seed 0    # needs a new folder
python predict.py $MODEL $D/dev.input.jsonl $D/dev.pred.jsonl --adapter $D/extractor/epoch1
python score.py $D/dev.jsonl $D/dev.pred.jsonl
```

Seeds differ a lot. Compare recipes over at least three.

To extract facts and check them in one command, see [Extract and check](../../extract-and-check/README.md).

## Tests

Run `python -m unittest test_extractor` from this folder. It uses fictional passages and needs no GPU. One test fixes the exact prompt, because trained adapters depend on it. The GPU scripts were tidied after the training runs. They were compared with the originals on a tiny random model on the CPU, but have not been run on a GPU since.
