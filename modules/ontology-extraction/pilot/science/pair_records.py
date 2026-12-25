"""GLiNER2 structured extraction view. Keep only complete schema records."""

from pathlib import Path
import sys
import json

from pair_candidates import SCHEMAS
from exclusions import lines, check
from spans import parse


def records(model, row):
    props = SCHEMAS[row["family"]]
    schema = {}
    for prop in props:
        a, v, b = prop.split("|")
        check(v not in schema and a != b, "non-unique schema fields")
        schema[v] = [a + "::str", b + "::str"]
    result = model.extract_json(
        row["text"], schema, threshold=0.2, include_confidence=True, include_spans=True
    )
    links = {}
    incomplete = 0
    for k, prop in enumerate(props, 1):
        a, v, b = prop.split("|")
        for record in result.get(v, []):
            s, o = record.get(a), record.get(b)
            if not s or not o:
                incomplete += 1
                continue
            for z in [s, o]:
                check(row["text"][z["start"] : z["end"]] == z["text"], "span mismatch")
            claims, _ = parse(
                row["text"], props, dict(raw=f"{s['text']}|{k}|{o['text']}")
            )
            for key, loc in claims.items():
                score = min(s["confidence"], o["confidence"])
                if key not in links or score > links[key]["record_score"]:
                    links[key] = dict(triple=key, evidence=loc, record_score=score)
    return dict(id=row["id"], incomplete=incomplete, candidates=list(links.values()))


def run(folder, split, assets):
    import torch

    torch.set_num_threads(3)
    from gliner2 import GLiNER2

    model = GLiNER2.from_pretrained(str(assets / "gliner"))
    with (folder / f"{split}-records.jsonl").open("x") as out:
        for x in lines(folder / f"{split}.jsonl"):
            print(json.dumps(records(model, x)), file=out, flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))
