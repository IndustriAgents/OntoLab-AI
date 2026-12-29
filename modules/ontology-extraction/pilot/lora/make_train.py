"""python3 -B make_train.py LABELLED.jsonl OUT.jsonl [--arm edits|control]

Six copies of every passage. "control" keeps the schema or rewords it, so the answer never changes.
"edits" also gives three of the six copies one or two rule-made schema changes.
"""
import argparse
import random

import rows
import schema_edits as edits

COPIES = 6


def copy_of(row, number, change):
    rng = random.Random(f"{row['id']}:{number}")
    schema, facts = row["schema"], edits.unique(row["facts"])
    if change and number >= COPIES // 2:
        for name in rng.sample(["permute", "reverse", "remove", "merge"], rng.choice([1, 2])):
            changed = edits.EDITS[name](schema, facts, rng)
            if changed:
                schema, facts = changed
    if rng.random() < .5:
        schema, facts = edits.reword(schema, facts)
    for f in facts:
        if f["s"] not in row["text"] or f["o"] not in row["text"] or f["p"] not in schema:
            raise ValueError(f"{row['id']}: fact not grounded in the passage and schema")
    return {"id": f"{row['id']}:{number}", "family": row["family"], "text": row["text"],
            "schema": schema, "facts": facts}


def build(labelled, arm="edits"):
    out = [copy_of(row, number, arm == "edits") for row in labelled for number in range(COPIES)]
    random.Random(5).shuffle(out)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("labelled")
    parser.add_argument("out")
    parser.add_argument("--arm", choices=("edits", "control"), default="edits")
    args = parser.parse_args()
    made = build(rows.load(args.labelled), args.arm)
    rows.save(args.out, made)
    print(args.arm, "examples", len(made), "facts", sum(len(x["facts"]) for x in made))
