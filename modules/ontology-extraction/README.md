# Ontology extraction

From the repository root, run `python3 scripts/workspace.py demo ontology-extraction` after setup. This validates fictional examples and prepares schema-conditioned JSONL targets. The example includes two distinct roles, typed values and an empty passage. No model is trained.

## Optional: fact extraction pilot

The [`pilot/`](pilot/README.md) folder holds an optional pilot in which two annotators
independently extract facts from short passages. It is not needed to use this module. It requires
Python 3.10+ and a separate private data folder. Its data is not approved for redistribution, and
its registry of reserved items is partial; see the [pilot README](pilot/README.md) before using
either.
