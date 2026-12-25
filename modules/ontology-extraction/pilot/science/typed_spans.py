"""Generate typed, source-backed mentions alongside GLiNER2 relation proposals."""

import json
from pathlib import Path
import sys
import time

from exclusions import lines, check
from span_model import propose


def extract_types(model, text, properties):
    types = list(dict.fromkeys(t for p in properties for t in p.split("|")[::2]))
    output = model.extract_entities(
        text, types, threshold=0.15, include_spans=True, include_confidence=True
    )["entities"]
    check(set(output) <= set(types), "unexpected entity label")
    for records in output.values():
        for entity in records:
            check(
                text[entity["start"] : entity["end"]] == entity["text"],
                "invalid mention",
            )
    return output


def run(files, split, frozen):
    import torch

    torch.set_num_threads(5)
    from gliner2 import GLiNER2
    from evaluation_schema import PROPERTIES

    if split == "fresh":
        from pair_schema import FRESH

        PROPERTIES.update(FRESH)
    model = GLiNER2.from_pretrained(str(frozen / "gliner"))
    start = time.monotonic()
    with (files / f"{split}-spans.jsonl").open("x") as out:
        for i, row in enumerate(lines(files / f"{split}.jsonl"), 1):
            check(row["split"] == split, "split mismatch")
            props = PROPERTIES[row["family"]]
            baseline = propose(model, row)
            typed = extract_types(model, row["text"], props)
            print(json.dumps(dict(**baseline, typed=typed)), file=out, flush=True)
            if i % 10 == 0:
                print(i, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))
