"""Frozen local span-extraction comparator, with joint and per-property views."""

import json
from pathlib import Path
import sys
import time

from evaluation_schema import PROPERTIES
from exclusions import check, lines


def propose(model, row):
    properties = PROPERTIES[row["family"]]
    schema = {prop.split("|")[1]: prop.replace("|", " ") for prop in properties}
    check(len(schema) == len(properties), "ambiguous verb")
    sources = {}
    for mode, props in [("joint", schema)] + [
        ("single", {k: v}) for k, v in schema.items()
    ]:
        result = model.extract_relations(
            row["text"],
            props,
            threshold=0.15,
            include_spans=True,
            include_confidence=True,
        )
        for label, pairs in result["relation_extraction"].items():
            if not pairs:
                continue
            verb = label.split(":", 1)[0]
            check(verb in props, "unrecognized relation")
            code = list(schema).index(verb) + 1
            for pair in pairs:
                head, tail = pair["head"], pair["tail"]
                for x in (head, tail):
                    check(
                        row["text"][x["start"] : x["end"]] == x["text"], "span mismatch"
                    )
                key = f"{head['text']}|{code}|{tail['text']}"
                views = sources.setdefault(key, {})
                views[mode] = max(
                    views.get(mode, 0.0), min(head["confidence"], tail["confidence"])
                )
    return dict(id=row["id"], raw="\n".join(sources), capped=False, scores=sources)


def run(source, folder, split):
    import torch

    torch.set_num_threads(3)
    from gliner2 import GLiNER2

    model = GLiNER2.from_pretrained(str(folder / "gliner"))
    start = time.monotonic()
    with (folder / f"{split}-gliner.jsonl").open("x") as f:
        for i, row in enumerate(lines(source / f"{split}-reserved.jsonl"), 1):
            check(row["split"] == split, "wrong split")
            print(json.dumps(propose(model, row)), file=f, flush=True)
            if i % 10 == 0:
                print(i, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
