"""Small fictional predictions for the offline evaluator."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from evaluate import evaluate, fingerprint, index


def fixture(folder):
    refs, predictions = [], []
    for n, (family, maker) in enumerate([
        ("pump", "Aster"), ("pump", "Brin"), ("motor", "Dell"),
        ("motor", ""), ("valve", "Fenn"), ("valve", "Gale"),
    ]):
        subject = f"{family} {n}"
        text = f"{maker} built {subject}." if maker else f"Eon inspected {subject}."
        facts = [dict(s=subject, p="maker", o=maker)] if maker else []
        schema = {"maker": dict(definition="was manufactured by", domain=family, range="Company")}
        refs.append(dict(id=str(n), text=text, schema=schema, family=family, facts=facts))
        predictions.append(dict(id=str(n), status="ok", facts=facts))

    for name, rows in (("reference", refs), ("predictions", predictions)):
        with (folder / (name + ".jsonl")).open("x", encoding="utf-8") as file:
            for row in rows:
                print(json.dumps(row), file=file)
    run = dict(model="Fictional extractor", method="single-pass", access="guided",
               predictions="predictions.jsonl", predictions_sha256=fingerprint(index(predictions)))
    return dict(dataset="Fictional equipment", split="demo", reference="reference.jsonl",
                reference_sha256=fingerprint(index(refs)), runs=[run])


def demo():
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        return evaluate(fixture(folder), folder)
