# Optional later evaluation: released AutoRE vs. Qwen

`auto_compare.py` prepares inputs and scores saved outputs. It never trains, downloads,
starts a server or runs a model. No results exist yet.

## Protocol

- **Data:** the entire pinned Re-DocRED test file, verified by SHA-256. There is no subset option.
- **Matching:** AutoRE, Qwen base and Qwen adapter get the same document text and the same
  scorer, `redocred.fact_sets(..., "source")`. Prompts and schema presentation can differ by system.
- **Failures:** a record with an error or null output scores as an empty generation. It stays
  in the totals and is listed under `errors`. Missing, duplicate, unexpected or malformed
  records stop scoring.
- **Interpretation:** this is a separate matched local protocol. Do not compare its numbers
  with figures from papers.

## Before training

Run `prepare`, then add every row of `PANEL/reserved.jsonl` to the full registry **before
training**. Strictly exclude all benchmark relatives from training: every split and version of
DocRED and Re-DocRED, plus copies, translations, paraphrases and other derivatives. The script
cannot check this, nor what the released AutoRE adapters were trained on. Report both with any result.

## Steps

`TEST_DIR` holds the pinned `test.json` and `properties.json`. `schema.json` maps exactly the
same 96 PIDs to `{definition, domain, range}`.

```bash
export PYTHONPATH=path/to/OntoLab/research/eval/benchmarks
python auto_compare.py prepare TEST_DIR schema.json PANEL
```

`PANEL` must not exist yet. Next, generate outputs separately:

1. Run the existing `redocred_autore.py --panel PANEL` with its released adapters and server.
   It writes `PANEL/autore/ID.json`.
2. Run `finetune.py predict` on `PANEL/qwen.jsonl` twice, once with `--base` and once with the
   adapter. Keep all other settings identical.

```bash
python auto_compare.py score TEST_DIR PANEL --base base.jsonl --adapter adapter.jsonl --out report.json
```

## Reading the report

- `counts` and each entry in `cases` are `[true positives, predicted, gold]`.
- `paired_f1` holds `[delta, low, high]` in F1 points. The key `adapter,autore` means
  `paired_f1(adapter, autore)`; confirm the sign against the two `f1` values.
- `non_pid_predicates` counts predicates that are not PIDs in `properties.json`. If it is not
  zero, check how the scorer treats them before trusting that model's score.

## Tests

`python -m unittest test_auto_compare` uses synthetic documents and a dummy scorer, so it needs
neither the benchmark nor the sibling repo.
