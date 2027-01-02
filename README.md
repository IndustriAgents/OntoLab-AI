# OntoLab-AI

[OntoLab KG Extractor v1.0](modules/kg-extractor/README.md) extracts directed facts with one Qwen3-8B pass and a rank-16 LoRA adapter. It returns source mentions and unambiguous character offsets for review.

## Extract facts

The repository includes code and fictional examples. The v1.0 weights and training data remain private. You can run the offline demos without either.

Use Python 3.11. Set BASE to the local Qwen3-8B directory, ADAPTER to the v1.0 adapter and WORK to private storage outside the checkout.

```sh
python -m pip install -r modules/kg-extractor/requirements.txt
python modules/kg-extractor/extract.py "$BASE" "$WORK/input.jsonl" "$WORK/run" --adapter "$ADAPTER"
```

See the [extractor guide](modules/kg-extractor/README.md) for input, training and migration instructions. The [benchmark suite](modules/benchmarking/README.md) includes the searchable leaderboard, evaluation commands and historical results.

## Offline checks and demos

Use Python 3.10+, Node 20+, npm and Make. Setup installs the locked [question bank](modules/question-bank/README.md) validator. Checks and demos need no model or provider credentials.

```sh
make setup
make check
make demo
```

To run one demo, use `python3 scripts/workspace.py demo kg-extractor` or `python3 scripts/workspace.py demo question-bank`. Set `ONTOLAB_DATA_DIR` to choose output storage. Each run creates a fresh directory under `experiments/<module>/`. The default storage root is `../OntoLab-Data/local`.

## Companion checks

- Compare bundled fixtures with [OntoLab-Data](https://github.com/IndustriAgents/OntoLab-Data) using `python3 scripts/workspace.py demo --public-data ../OntoLab-Data`. The demos always read the bundled copies.
- From OntoLab-Data, run `python3 scripts/check.py --routes PATH_TO_QUESTION_BANK_RESULTS_JSONL` using the printed result path.
- From [OntoLab](https://github.com/IndustriAgents/OntoLab), run `npm run --silent companion -- ai ../OntoLab-AI` to preview a candidate graph from the bundled motor answer.

## License and citation

IndustriAgents licenses the original software and its documentation under [MIT](LICENSE). Dependencies retain their own licenses.

The illustrative records in `modules/*/examples/` (JSON, JSONL and Turtle), question bank JSON schemas and `tests/routes.json` are data fixtures under [CC BY 4.0](LICENSE-DATA), consistent with [OntoLab-Data](https://github.com/IndustriAgents/OntoLab-Data/blob/main/LICENSING.md). Credit IndustriAgents, link to the source and license, and indicate changes when sharing them. Python and JavaScript validators are software under MIT.

See [CITATION.cff](CITATION.cff) for academic citation metadata.
