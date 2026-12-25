"""Replenish unresolved AI-only training rows from the screened reserve in fixed order."""

from collections import Counter
import json
from pathlib import Path
import sys

from exclusions import lines, check, sha
from package import resolve, grounded, targets
from panel_review import canonical, majority, ROLES
from prepare import dump
from validate import verify


def replenish(corpus, folder, votes):
    destination = folder / "revised500"
    original = {x["id"]: x for x in lines(corpus / "provenance.jsonl")}
    labels = {x["id"]: x for x in lines(folder / "train-panel.jsonl")}
    sources = [original[k] for k in labels]
    missing = [k for k in original if k not in labels]
    check(
        set(missing) == {x["id"] for x in lines(folder / "panel-unknown.jsonl")},
        "missing audit",
    )
    reserve, _ = resolve(
        corpus, corpus / "audit-trail" / "reserve-annotations", "spare.jsonl", "b", True
    )
    pool = [row for row in reserve if row[0]["id"] not in original]
    chosen = {}
    # Allocate same-family replacements before backfilling, irrespective of label counts.
    for k in missing:
        for i, (src, _, _) in enumerate(pool):
            if src["family"] == original[k]["family"]:
                chosen[k] = pool.pop(i)
                break
    for k in missing:
        if k not in chosen:
            chosen[k] = pool.pop(0)
    audit = json.loads((votes / "answers.json").read_text())
    tasks = json.loads((votes / "tasks.json").read_text())
    check(
        set(audit) == set(tasks) == {v["key"] for _, _, v in chosen.values()},
        "unexpected reserve items",
    )
    trail = []
    for k, (src, row, vote) in chosen.items():
        key = vote["key"]
        props, text = tasks[key]
        check(
            text == row["text"]
            and props
            == [
                "|".join([s["domain"], s["definition"], s["range"]])
                for s in row["schema"].values()
            ],
            "wrong reserve passage",
        )
        first = [[f["s"], int(f["p"][1:]), f["o"]] for f in row["facts"]]
        final = first
        reviews = {}
        if canonical(row, first) != canonical(row, audit[key]) or audit[key] is None:
            reviews = {
                role: json.loads((votes / (role + ".json")).read_text())[key]
                for role in ROLES
            }
            final, _, invalid = majority(row, reviews)
            check(final is not None and not invalid, "unresolved reserve")
        labels[row["id"]] = dict(
            row, label_source="ai-reserve-review", facts=grounded(row, final)
        )
        sources.append(src)
        trail.append(
            dict(
                replaces=k,
                original_vote=vote,
                blind=audit[key],
                panel=reviews,
                final=final,
            )
        )
    rows = list(labels.values())
    check(len(rows) == 500 and len({x["family"] for x in rows}) == 25, "training quota")
    links = [t for x in rows for t in targets(x)]
    destination.mkdir()
    hashes = {}
    for name, data in [
        ("train", rows),
        ("targets", links),
        ("provenance", sources),
        ("replacements", trail),
    ]:
        path = destination / (name + ".jsonl")
        dump(path, data)
        hashes[path.name] = sha(path)
    summary = dict(
        items=len(rows),
        facts=sum(len(x["facts"]) for x in rows),
        empty=sum(not x["facts"] for x in rows),
        targets=len(links),
        replacements=len(trail),
        families=Counter(x["family"] for x in rows),
        sha256=hashes,
    )
    (destination / "summary.json").write_text(json.dumps(summary, indent=2))
    verify(destination, corpus)
    print({k: v for k, v in summary.items() if isinstance(v, int)})


if __name__ == "__main__":
    replenish(*map(Path, sys.argv[1:]))
