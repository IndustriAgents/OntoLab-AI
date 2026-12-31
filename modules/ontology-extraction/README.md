# Ontology extraction

- [`extractor/`](extractor/README.md) trains and runs the model that turns a passage and an ontology into facts. Training and prediction need a GPU.
- `examples/` and `preprocessing/` hold a small offline demo.

From the repository root, run `python3 scripts/workspace.py demo ontology-extraction` after setup. This validates fictional examples and prepares schema-conditioned JSONL targets. The example includes two distinct roles, typed values and a passage without facts. No model is trained.

Earlier extraction experiments were removed. They remain under the tag [`research-pilot-2026-12`](https://github.com/IndustriAgents/OntoLab-AI/tree/research-pilot-2026-12/modules/ontology-extraction/pilot).
