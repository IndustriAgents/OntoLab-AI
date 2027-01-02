# OntoLab KG Extractor v1.0

One Qwen3-8B generation extracts directed facts from a passage and its ontology. Version 1.0 is the single-pass rank-16 LoRA checkpoint trained with seed 1 for one epoch. It is a research model. Its [prompt](prompt.txt) asks for every property, including properties with no supported pairs. The model copies names from the passage. Entity linking is a separate task.

## Run locally

Use Python 3.11, a local Qwen3-8B base including its tokenizer and the matching adapter. Set BASE and ADAPTER to those directories and WORK to private storage. The adapter needs adapter_config.json and adapter_model.safetensors. Weights stay outside Git.

```sh
python -m pip install -r modules/kg-extractor/requirements.txt
python modules/kg-extractor/extract.py "$BASE" "$WORK/input.jsonl" "$WORK/run" --adapter "$ADAPTER"
```

Omit `--adapter` to use `~/.local/share/ontolab/models/kg-extractor`. The extractor verifies the installed weights against the v1.0 checksum. Pass a different checkpoint with `--adapter` to run a custom model. Use a fresh output directory.

Inference uses FP16, greedy decoding, thinking disabled and a 2,048-token answer limit. The default batch size is eight, sorted by prompt length. Use `--batch 1` for lower memory use. Changes to batch size, precision or prompt can affect predictions.

Each input line needs a unique ID, text and an ordered property dictionary.

```json
{"id":"c01","text":"Brin built pump K2.","schema":{"maker":{"definition":"was manufactured by","domain":"Pump","range":"Company"}}}
```

The expected model reply is `{"maker":[["pump K2","Brin"]]}`. The command saves the input and writes one record per passage to facts.jsonl in input order.

```json
{"id":"c01","status":"ok","facts":[{"s":"pump K2","p":"maker","o":"Brin","source_s":"pump K2","source_o":"Brin","span_s":[11,18],"span_o":[0,4]}]}
```

Each property accepts up to 16 pairs. A truncated answer, missing key, extra key or malformed pair invalidates the entire reply. Failures have error status and zero facts. A valid reply with all lists empty has ok status. Identical triples collapse. Spans use zero-based, end-exclusive character positions. Missing or ambiguous mentions receive null spans. Review the evidence before accepting any relation.

## Training

The offline demo converts fictional annotations into training JSONL. Run `python3 scripts/workspace.py demo kg-extractor` from the repository root. Training rows add a complete `facts` list to the input. Each fact has `s`, `p` and `o`, with both endpoints copied from the passage. Use `[]` for a verified negative.

```sh
python modules/kg-extractor/train.py "$BASE" "$WORK/train.jsonl" "$WORK/new-adapter"
```

The CUDA trainer uses one epoch, LoRA rank 16, alpha 32, dropout 0.05, AdamW with peak learning rate 0.0001 and batches of eight. Each supervised answer token has equal weight within a batch. Version 1.0 used six prepared schema variants per passage. Supply those variants as individual records with distinct IDs to reproduce that training setup.

## Evaluation and migration

Use the [guided evaluation protocol](../benchmarking/README.md) for new results. The development labels were AI-reviewed and repeatedly used for model selection. Independent evaluation is still needed. The [historical Text2KGBench scores](../benchmarking/TEXT2KG.md) belong to earlier systems.

Existing inference inputs and prediction fields are preserved. The subject and object now use source strings. The archived Text2KGBench prototype used canonical labels. Replace older flat training targets with complete facts lists. The training command no longer takes a validation file. Earlier experiments, prompts and adapters are archived separately.
