# QLoRA pilot: Qwen/Qwen3-8B

`finetune.py` has three commands:

| Command | Needs | Purpose |
|---|---|---|
| `preflight` | Python 3.10+ only | Validate data, reviews and held-out separation |
| `train` | GPU, `infer.py`, requirements | Run preflight, then train a LoRA adapter |
| `predict` | GPU, `infer.py`, `score.py`, requirements | Run the adapter, or with `--base` the bare model, on a reserved eval file and score it |

No data is included. You supply human-approved rows; nothing here generates gold.

**Status:** `test_train` and tokenizer encoding of 20 fictional cases were tested offline
with `transformers==4.57.1` and `Qwen/Qwen3-8B` revision
`b968826d9c46dd6066d109eabc6255188de91218`. GPU `train` and `predict` are **untested**.
Do a short GPU trial first. There are no training results, and nothing here supports a
performance claim.

## Before training

- **Reserve every pilot and benchmark source**, plus near relatives: the same family or
  source document, paraphrases, translations and derived items. None may enter training.
- **The `reserve.py` registry is partial and not sufficient.** Add all benchmark,
  validation and sealed items to it.
- **Get explicit human approval** of the completed registry and of every training row.
  Passing preflight is not approval.
- **Use fresh sealed families** for the before/after comparison. Never reuse
  confirmation data, for tuning or as a test.

## Inputs

All files are UTF-8. Values in `<...>` are placeholders. Keep every file below in
`$PRIVATE`, a folder outside this repo.

### `train.jsonl`: one item per line

```json
{"id":"<id>","family":"<family>","split":"train","text":"<source text>","schema":{"p1":{"definition":"<meaning>","domain":"<Type>","range":"<Type or literal>"}},"facts":[{"s":"<surface>","p":"p1","o":"<surface>","e":"<quote>"}]}
```

- Literal ranges are `integer`, `decimal`, `date` and `string`.
- `e` is a contiguous quote from `text`; `s` and `o` appear exactly inside `e`.
- `facts` is always present. Use `[]` only when a reviewer confirmed there are none.
- Extra keys are rejected. Provenance goes in the manifest.

### `manifest.json`: provenance, approval and hygiene

```json
{
  "train_sha256": "<SHA-256 of train.jsonl>",
  "benchmark_hygiene": {
    "no_benchmark_derived_rows": true,
    "no_heldout_derived_rows": true,
    "declared_by": "<person>",
    "declared_on": "<YYYY-MM-DD>",
    "method": "<how this was checked>"
  },
  "reviews": {
    "<row id>": {
      "source": "<stable source document ID>",
      "rights": "<permission or licence>",
      "annotator": "<person>",
      "reviewer": "<person>",
      "reviewed_on": "<YYYY-MM-DD>",
      "human_reviewed": true,
      "complete": true,
      "approved": true
    }
  }
}
```

`complete` means that every fact in the text expressible in the schema is annotated.
Set the `true` values only after a person has done the work. Editing `train.jsonl`
changes its hash and invalidates the approval. Get the hash with
`sha256sum "$PRIVATE/train.jsonl"`.

### `registry.jsonl`: everything reserved from training

```json
{"id":"<id>","family":"<family>","split":"sealed","source":"<stable source document ID>","text":"<exact item text>"}
```

Register every explore, confirm, diagnostic, machine, benchmark, validation and sealed
item **before training**. Use the same source IDs as the manifest. `predict` accepts only items that
were in the registry used for training.

### Eval files, such as `sealed.jsonl`

These use the training item format with a non-train `split` and three optional keys:

- `facts`: gold. If any item has it, `predict` also writes metrics.
- `pair`: shared by exactly two labeled items with the same split and text but
  different schemas. Omit it or use `null` for ordinary items.
- `source`: informational. Overlap checks use the registry's `source`.

`sealed` is for a final evaluation on new families never used in the pilot, tuning or
training. The script does not limit how often you use it; run each mode only once.
`infer.py` does not know this split, so its CLI and that of `score.py` reject sealed
files; `predict` accepts and scores them.

## Usage

Run from this folder, with `infer.py` and `score.py` beside `finetune.py`. They supply
the prompt, target format, answer contract and scoring. `$PRIVATE` must already exist.
`registry.jsonl` is the completed registry, not the partial `registry.pilot.jsonl`.

```sh
PRIVATE="<private folder outside this repo>"
REVISION="b968826d9c46dd6066d109eabc6255188de91218"

# 1. Tests and data checks (standard library only)
python -m unittest test_train -v
python finetune.py preflight --train "$PRIVATE/train.jsonl" \
  --manifest "$PRIVATE/manifest.json" --registry "$PRIVATE/registry.jsonl" \
  --heldout "$PRIVATE/sealed.jsonl"

# 2. Install, and download the pinned model
python -m pip install -r requirements-train.txt
hf download Qwen/Qwen3-8B --revision "$REVISION"

# 3. Train after human approval (repeats preflight)
HF_HUB_OFFLINE=1 python finetune.py train --train "$PRIVATE/train.jsonl" \
  --manifest "$PRIVATE/manifest.json" --registry "$PRIVATE/registry.jsonl" \
  --heldout "$PRIVATE/sealed.jsonl" --revision "$REVISION" --output "$PRIVATE/run-01"

# 4. Once settings are final: before (bare model) and after (adapter), same sealed file
HF_HUB_OFFLINE=1 python finetune.py predict --run "$PRIVATE/run-01" \
  --input "$PRIVATE/sealed.jsonl" --registry "$PRIVATE/registry.jsonl" \
  --output "$PRIVATE/sealed-base.jsonl" --base
HF_HUB_OFFLINE=1 python finetune.py predict --run "$PRIVATE/run-01" \
  --input "$PRIVATE/sealed.jsonl" --registry "$PRIVATE/registry.jsonl" \
  --output "$PRIVATE/sealed-adapter.jsonl"
```

`--heldout` accepts several files. Training options and defaults: `--epochs 3`,
`--lr 1e-4`, `--rank 16`, `--accumulate 8`, `--max-length 4096`, `--seed 0`. These are
starting points, not tuned values. If you tune them, use fresh validation families,
registered before training and separate from the confirmation and sealed ones. Then
freeze the settings before the sealed test.

## Behaviour

- **Training sequence:** the exact non-thinking generation prompt used by `predict`,
  then the assistant JSON and the end token. Loss covers only the JSON and end token.
  Any sample that is invalid or longer than `--max-length` stops the run; nothing is
  truncated or skipped.
- **Same conditions:** both `predict` modes take the model revision from `run.json` and
  use the same quantization and greedy decoding. They refuse to run if `infer.py`, the
  registry or the ML package versions changed since training. Use the same
  `--max-new-tokens` (default 2048) for both.
- **Outputs** are owner-only on POSIX systems and never overwritten. There is no
  experiment tracker or upload. The only network use is Hugging Face downloads.
- **Failed runs:** a run directory without `run.json` is incomplete. Remove it or choose
  another name. There are no checkpoints or resume.
- **Predictions** have one line per item and no header: `id`, `call` (always 0), `mode`
  (`base` or `adapter`), `raw`, `facts`, `error`, `prompt_tokens`, `output_tokens`
  (including the end token) and `latency_s` (measured generation time, excluding model
  loading). They are written after all items finish. The `score.py` CLI cannot read
  this file because it is not an `infer.py` output.
- **Invalid output:** answers are parsed with `infer.check_facts`. One bad fact, an
  unknown key or property, malformed JSON or cut-off output makes the whole answer
  invalid: `facts` is `null`, `error` says why and `raw` keeps the output.
- **Ungrounded facts** stay in the predictions. Scoring reports results `before` and
  `after` removing them.
- **Metrics:** labeled input also produces `<output>.metrics.json`, computed with
  `score.score_item` and `score.summarize`. Bad gold or pairs stop the run before the
  model loads. When comparing two reports, check that `run_sha256`, `input_sha256` and
  `max_new_tokens` match.

Keep training data, manifests, registries, adapters and predictions private. Adapters
can memorize training text.

## What preflight cannot establish

Passing preflight **does not prove absence of contamination**.

- Reviews, completeness, rights and benchmark hygiene are declarations. The script
  checks that they are present, not that they are true.
- Overlap checks cover only registered items. Unregistered benchmarks and whatever
  Qwen saw in pretraining are invisible to it.
- Near-duplicate matching compares 5-character sequences after normalizing case,
  punctuation and numbers. The 0.6 threshold is uncalibrated. It can miss paraphrases,
  translations and renamed entities, and can flag harmless short or formulaic text.
  Accurate `family` and `source` values are the main protection.
- Evidence checks confirm copied strings, not meaning, entity types or whether a
  literal is a valid number or date.
- A number is rejected if it looks cut from a longer one, so `1` in `1,2,3` also fails.

## Experiment limits

- A small corpus can overfit. Training loss is not evidence of generalization, and
  the script has no validation loop or early stopping.
- Compare the adapter with `predict --base`, not with Ollama results from `infer.py`.
  That runtime uses different quantization, context limits and JSON-constrained decoding.
- Choosing models or settings from sealed results uses up that set as held-out data.
  Do not let its scores tune the next scale; use new families for the next validation
  and sealed sets.
- A seed is set, but GPU results may still vary slightly.
- Training needs one CUDA GPU with bfloat16 support. Memory use grows with sequence
  length; it has not been measured here.
