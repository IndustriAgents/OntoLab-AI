# OntoLab-AI

Research code that turns text into facts for an ontology. One model proposes facts and a second one checks each against the text. Offline demos with fictional examples need no GPU or provider credentials.

## Extract and check facts

1. The [extractor](modules/ontology-extraction/extractor/README.md), a fine-tuned Qwen3-8B, reads a passage and its ontology and answers four times.
2. The [fact checker](modules/fact-checker/README.md), a fine-tuned Qwen3-14B, scores each proposed fact against the passage.
3. A fixed rule combines the score with the number of answers that hold the fact, and keeps or drops it.

One command combines all three steps: see [Extract and check](modules/extract-and-check/README.md) for its use, results and limits. It is experimental. The complete command has been tested only with stand-ins for the models; a full GPU run is still pending. It needs your own trained adapters, which are not included. A person should review the facts it keeps.

## How the projects work together

- [OntoLab](https://github.com/IndustriAgents/OntoLab) is the application for building ontologies and reviewing extracted facts. These demos run independently and never modify an OntoLab project.
- [OntoLab-Data](https://github.com/IndustriAgents/OntoLab-Data) publishes the example ontologies, annotations and routing cases. OntoLab-AI bundles copies so you can run it on its own. Editing a file in OntoLab-Data does not change the demo inputs.
- **OntoLab-AI** holds the extraction and checking code. Its demos turn annotated passages into training examples and replay simulated routing decisions. They train no model and call no live service.

For example, the [motor ontology](https://github.com/IndustriAgents/OntoLab-Data/blob/main/ontologies/industrial/motor.ttl) defines a manufacturer relationship. The [example request](modules/question-bank/examples/systemone.json) names Siemens in the passage but offers ABB and Bosch as candidates. In the first [routing case](modules/question-bank/tests/routes.json), the router requests extraction of the missing value even though one candidate scores highly. The demo reports that action without calling a model.

## Getting started

Use Python 3.10+, Node 20+, npm and Make. Run from this directory.

```sh
make setup
make check
make demo
```

Setup installs the locked question-bank validator. Checks and demos run offline after setup. Run one module with `python3 scripts/workspace.py demo question-bank` or `python3 scripts/workspace.py demo ontology-extraction`.

If you want both repositories, clone OntoLab-Data beside OntoLab-AI before you run the demos. Demo output goes to `../OntoLab-Data/local`. To change it, run for example `export ONTOLAB_DATA_DIR=../ontolab-output` first. Relative paths resolve from this repository. Each demo creates a fresh directory under `experiments/<module>/`. The workspace script prints the result path.

## Optional companion checks

After setup, run `python3 scripts/workspace.py demo --public-data ../OntoLab-Data` to compare all ten shared files byte for byte before running the bundled demos. This option is separate from the output directory set by `ONTOLAB_DATA_DIR`. To check the routing output, go to the OntoLab-Data folder and run `python3 scripts/check.py --routes PATH_TO_QUESTION_BANK_RESULTS_JSONL` with the printed question-bank result path.

With OntoLab alone as a companion, run `npm run --silent companion -- ai ../OntoLab-AI` from OntoLab to turn the bundled motor answer into a candidate graph preview.

## Modules

- [Extract and check](modules/extract-and-check/README.md) is the full command. It uses the next two modules.
- [Ontology extraction](modules/ontology-extraction/README.md) trains and runs the extractor. Its demo validates fictional annotations and prepares supervised JSONL examples.
- [Ontology fact checker](modules/fact-checker/README.md) trains and runs the yes/no checker. Its demo loads no model.
- [Question bank](modules/question-bank/README.md) validates schemas and evidence, then replays illustrative routing decisions. See [routing](modules/question-bank/routing/replay.py).

The examples and checks are preserved with their checksum manifests. Keep reference inputs stable and add new fixtures separately. The OntoLab application already reads the question bank examples and schemas. Building question banks from an ontology and running the models inside the application are future work.

## Adding capabilities

Keep module-specific code and tests under modules. Register a demo in `registry/modules.json` and its check in `scripts/workspace.py`. Keep trained models, private passages, answer keys and results outside the repository, and review staged files before each commit.

## License and citation

IndustriAgents licenses the original software and its documentation under [MIT](LICENSE). Dependencies retain their own licenses.

The illustrative records in `modules/*/examples/` (JSON, JSONL and Turtle), question bank JSON schemas and `tests/routes.json` are data fixtures under [CC BY 4.0](LICENSE-DATA), consistent with [OntoLab-Data](https://github.com/IndustriAgents/OntoLab-Data/blob/main/LICENSING.md). Credit IndustriAgents, link to the source and license, and indicate changes when sharing them. Python and JavaScript validators are software under MIT.

See [CITATION.cff](CITATION.cff) for academic citation metadata.
