"""Audit machine supervision and assemble independent references without model predictions."""

import json
from pathlib import Path
import sys
from collections import Counter

from evaluation_schema import PROPERTIES
from exclusions import lines, check
from holdout import DEV, TEST
from package import grounded
from prepare import dump


def summarize(rows):
    counts = Counter(items=len(rows))
    for row in rows:
        a, b = row["first"], row["second"]
        if a is None or b is None:
            counts["unresolved_vote"] += 1
            continue
        x, y = set(map(tuple, a)), set(map(tuple, b))
        counts.update(
            first=len(x),
            second=len(y),
            shared=len(x & y),
            same=int(x == y),
            both_empty=int(not x and not y),
            first_only_positive=int(bool(x) and not y),
            second_only_positive=int(bool(y) and not x),
        )
        if "final" in row:
            counts["changed_agreement"] += int(
                x == y and (row["final"] is None or x != set(map(tuple, row["final"])))
            )
    counts["triple_f1"] = (
        2 * counts["shared"] / max(1, counts["first"] + counts["second"])
    )
    return counts


def audit(source, work, output):
    tasks = json.loads((work / "tasks.json").read_text())
    answers = json.loads((work / "answers.json").read_text())
    train = {r["id"]: r for r in lines(source / "train.jsonl")}
    rows = []
    for i, sample in enumerate(lines(source / "human-audit-100.jsonl")):
        x = train[sample["id"]]
        key = f"a{i:03}"
        group = tasks[x["family"]]
        check(x["text"] == group["passages"][key], "wrong training passage")
        check(
            group["properties"]
            == [
                "|".join((p["domain"], p["definition"], p["range"]))
                for p in x["schema"].values()
            ],
            "wrong training schema",
        )
        first = [[f["s"], int(f["p"][1:]), f["o"]] for f in x["facts"]]
        second = answers[key]
        if second is not None:
            grounded(x, second)
        rows.append(
            dict(
                id=x["id"],
                family=x["family"],
                first=first,
                second=second,
                human_reviewed=False,
                quarantine=second is None or sorted(first) != sorted(second),
            )
        )
    check(
        len(rows) == len(answers) == len(set(x["id"] for x in rows)) == 100,
        "audit size",
    )
    dump(output / "ai-audit.jsonl", rows)
    exclude = {x["id"] for x in rows if x["quarantine"]}
    dump(output / "quarantine.jsonl", (x for x in rows if x["quarantine"]))
    dump(
        output / "train-filtered.jsonl",
        (x for x in train.values() if x["id"] not in exclude),
    )
    return dict(
        summarize(rows), quarantine=len(exclude), retained=len(train) - len(exclude)
    )


def assemble(source, work, output, split):
    families, start, size = (DEV, 0, 15) if split == "validation" else (TEST, 75, 12)
    tasks = json.loads((work / "tasks.json").read_text())
    rows, votes = [], []
    for i, x in enumerate(lines(source / (split + "-reserved.jsonl")), start):
        key = f"e{i:03}"
        family = x["family"]
        check(family in families and x["split"] == split, "wrong family or split")
        group = tasks[family]
        check(
            group["properties"] == PROPERTIES[family]
            and group["passages"][key] == x["text"],
            "annotation task mismatch",
        )
        first, second, final = [
            json.loads((work / folder / (family + ".json")).read_text())[key]
            for folder in ("claude-opus-5-6", "claude-fable-5-2", "decisions")
        ]
        votes.append(dict(id=x["id"], key=key, first=first, second=second, final=final))
        schema = {
            f"p{j}": dict(
                zip(("domain", "definition", "range"), p.split("|"), strict=True)
            )
            for j, p in enumerate(PROPERTIES[family], 1)
        }
        facts = grounded(dict(x, schema=schema), final) if final is not None else None
        rows.append(
            dict(
                id=x["id"],
                family=family,
                split=split,
                schema=schema,
                text=x["text"],
                source=x["source"],
                facts=facts,
                human_reviewed=False,
            )
        )
    check(
        Counter(x["family"] for x in rows) == {f: size for f in families}, "wrong quota"
    )
    check(len({x["id"] for x in rows}) == len(rows), "duplicate")
    dump(output / (split + "-votes.jsonl"), votes)
    dump(output / (split + "-references.jsonl"), rows)
    return dict(
        summarize(votes),
        unknown=sum(x["facts"] is None for x in rows),
        facts=sum(len(x["facts"] or []) for x in rows),
    )


if __name__ == "__main__":
    source, work, output = map(Path, sys.argv[1:4])
    mode = sys.argv[4]
    check(mode in ("audit", "validation", "test"), "bad mode")
    result = (
        audit(source, work / "audit", output)
        if mode == "audit"
        else assemble(source, work, output, mode)
    )
    (output / (mode + "-agreement.json")).write_text(json.dumps(result, indent=2))
    print(result)
