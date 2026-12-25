"""Measure multiword recall at generation, alignment and verification, without target hints."""

import json
from pathlib import Path
import sys

from evaluation_schema import PROPERTIES
from evaluate import reach, rates
from exclusions import lines, check
from package import evidence
from spans import answer_lines, parse
from verifier import MODELS


def compare(folder, split, model):
    rows = []
    counts = [0, 0, 0]
    for x, output in zip(
        lines(folder / f"{split}-references.jsonl"),
        lines(folder / f"{split}-{model}.jsonl"),
        strict=True,
    ):
        check(x["id"] == output["id"], "wrong prediction")
        if model == "example":
            output["format"] = "json"
        truth = {(f["s"], int(f["p"][1:]), f["o"]) for f in x["facts"]}
        properties = PROPERTIES[x["family"]]
        links, _ = parse(x["text"], properties, output)
        raw = set()
        for line in answer_lines(output):
            parts = line.split("|")
            if len(parts) != 3:
                continue
            s, _, o = [v.strip() for v in parts]
            try:
                evidence(x["text"], s, o)
            except ValueError:
                continue
            raw.update((s, o))
        rows.append(
            dict(
                truth=truth, bare=raw, aligned={a for s, _, o in links for a in (s, o)}
            )
        )
        counts[0] += len(truth & links.keys())
        counts[1] += len(links)
        counts[2] += len(truth)
    return dict(
        bare=reach(rows, lambda x: x["bare"]),
        aligned=reach(rows, lambda x: x["aligned"]),
        proposals=rates(counts),
    )


if __name__ == "__main__":
    folder, split = Path(sys.argv[1]), sys.argv[2]
    models = MODELS + (("qwen",) if split == "validation" else ())
    result = {m: compare(folder, split, m) for m in models}
    (folder / f"{split}-mentions.json").write_text(json.dumps(result, indent=2))
