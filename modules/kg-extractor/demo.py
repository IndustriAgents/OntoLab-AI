"""Convert fictional annotations to the single-pass training format, offline."""
import json
from pathlib import Path
import sys

from extract import compact


def examples():
    folder = Path(__file__).parent / "examples"
    schema = json.loads((folder / "schema.json").read_text(encoding="utf-8"))
    with (folder / "passages.jsonl").open(encoding="utf-8") as file:
        for line in file:
            item = json.loads(line)
            if item["schema"] != schema["id"] or item["scope"] != "complete":
                raise ValueError("Invalid fixture")
            facts = []
            for fact in item["facts"]:
                subject = item["mentions"][fact["subject"]]["label"]
                obj = (item["mentions"][fact["object"]]["label"] if "object" in fact
                       else fact["literal"]["raw"])
                facts.append(dict(p=fact["property"], s=subject, o=obj))
            yield dict(id=item["id"], text=item["text"], schema=schema["properties"], facts=facts)


if __name__ == "__main__":
    with Path(sys.argv[1]).open("x", encoding="utf-8") as output:
        for example in examples():
            print(compact(example), file=output)
