# OntoLab-AI

Run offline experiments with ontology extraction and reusable question banks. The demos use fictional examples and require no provider credentials or GPU.

## How the projects work together

- [OntoLab](https://github.com/IndustriAgents/OntoLab) is the application for building ontologies and reviewing extracted facts. These demos run independently and never modify an OntoLab project.
- [OntoLab-Data](https://github.com/IndustriAgents/OntoLab-Data) publishes the example ontologies, annotations and routing cases. OntoLab-AI bundles copies so you can run it on its own. Editing a file in OntoLab-Data does not change the demo inputs.
- **OntoLab-AI** turns the annotated passages into training examples and replays simulated routing decisions. Training a model and calling a live decision service are outside the current demos.

For example, the [motor ontology](https://github.com/IndustriAgents/OntoLab-Data/blob/main/ontologies/industrial/motor.ttl) defines a manufacturer relationship. The [example request](modules/question-bank/examples/systemone.json) names Siemens in the passage but offers ABB and Bosch as candidates. In the first [routing case](modules/question-bank/tests/routes.json), the router requests extraction of the missing value even though one candidate scores highly. The demo reports that action without calling a model.

## Getting started

Use Python 3.10+, Node 20+, npm and Make. Run from this directory.

```sh
make setup
make check
make demo
```

Setup creates missing directories and installs the locked question-bank validator. Checks and demos run offline after setup. Run one module with `python3 scripts/workspace.py demo question-bank` or `python3 scripts/workspace.py demo ontology-extraction`.

If you want both repositories, clone OntoLab-Data beside OntoLab-AI before setup. Otherwise setup creates the working directories itself. Storage defaults to `../OntoLab-Data/local`. To change it, export `ONTOLAB_DATA_DIR` in your shell before setup and subsequent runs. Relative paths resolve from this repository. Each demo creates a fresh directory under `experiments/<module>/`. The workspace script prints the result path.

## Optional companion checks

After setup, run `python3 scripts/workspace.py demo --public-data ../OntoLab-Data` to compare all ten shared files byte for byte before running the bundled demos. This option is separate from the output directory set by `ONTOLAB_DATA_DIR`. To check the routing output from the Data checkout, run `python3 scripts/check.py --routes PATH_TO_QUESTION_BANK_RESULTS_JSONL` with the printed question-bank result path.

With OntoLab alone as a companion, run `npm run --silent companion -- ai ../OntoLab-AI` from OntoLab to turn the bundled motor answer into a candidate graph preview.

## Modules

- [Ontology extraction](modules/ontology-extraction/README.md) validates fictional annotations and prepares supervised JSONL examples. See [preparation](modules/ontology-extraction/preprocessing/prepare.py).
- [Ontology fact checker](modules/fact-checker/README.md) turns ontology properties into questions and holds the code to train a yes/no checker for the answers. The demo loads no model.
- [Question bank](modules/question-bank/README.md) validates schemas and evidence, then replays illustrative routing decisions. See [routing](modules/question-bank/routing/replay.py).

The examples and checks are preserved with their checksum manifests. Keep reference inputs stable and add new fixtures separately. Production inference, ontology compilation for question banks and application integration are future work.

## Adding capabilities

Keep module-specific code and tests under modules. Register the demo entry point in registry/modules.json and add a validation command in scripts/workspace.py. Shared code, contracts, infrastructure and a future gateway have reserved directories. No gateway starts during setup.

## License and citation

IndustriAgents licenses the original software and its documentation under [MIT](LICENSE). Dependencies retain their own licenses.

The illustrative records in `modules/*/examples/` (JSON, JSONL and Turtle), question bank JSON schemas and `tests/routes.json` are data fixtures under [CC BY 4.0](LICENSE-DATA), consistent with [OntoLab-Data](https://github.com/IndustriAgents/OntoLab-Data/blob/main/LICENSING.md). Credit IndustriAgents, link to the source and license, and indicate changes when sharing them. Python and JavaScript validators are software under MIT.

See [CITATION.cff](CITATION.cff) for academic citation metadata.
