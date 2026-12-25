"""Convert annotated examples to supervised targets without inventing negatives."""
import json
from pathlib import Path
import sys

examples = Path(__file__).resolve().parents[1] / "examples"
schema = json.loads((examples / "schema.json").read_text())
with Path(sys.argv[1]).open("x", encoding="utf-8") as output:
    for line in (examples / "passages.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["schema"] != schema["id"] or row["scope"] != "complete":
            raise ValueError(row["id"])
        sample = {
            "id": row["id"],
            "input": {"schema": schema, "text": row["text"]},
            "target": {k: row[k] for k in ("select", "heads", "mentions", "facts")},
        }
        print(json.dumps(sample, ensure_ascii=False), file=output)
