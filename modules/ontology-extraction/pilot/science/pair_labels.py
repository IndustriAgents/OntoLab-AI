"""Validate the independently supplied answers and bind them to the new panel."""

from collections import Counter
import json
from pathlib import Path
import sys

from ai_review import summarize
from exclusions import lines, check
from pair_schema import FRESH
from package import grounded
from prepare import dump


def assemble(folder, votes):
    tasks = json.loads((votes / "tasks.json").read_text())
    rows, history = [], []
    for i, x in enumerate(lines(folder / "fresh.jsonl")):
        key = f"f{i:03}"
        family = x["family"]
        props = FRESH[family]
        check(
            x["split"] == "fresh"
            and tasks[family]["properties"] == props
            and tasks[family]["passages"][key] == x["text"],
            "annotation mismatch",
        )
        first, second, final = [
            json.loads((votes / role / (family + ".json")).read_text())[key]
            for role in ("claude-opus-5-6", "claude-fable-5-2", "decisions")
        ]
        history.append(
            dict(id=x["id"], key=key, first=first, second=second, final=final)
        )
        schema = {
            f"p{k}": dict(
                zip(("domain", "definition", "range"), p.split("|"), strict=True)
            )
            for k, p in enumerate(props, 1)
        }
        facts = grounded(dict(x, schema=schema), final) if final is not None else None
        rows.append(
            dict(
                id=x["id"],
                family=family,
                split="fresh",
                text=x["text"],
                schema=schema,
                facts=facts,
                human_reviewed=False,
            )
        )
    counts = Counter(x["family"] for x in rows)
    check(len(counts) == 8 and set(counts.values()) == {12}, "wrong quota")
    check(len({x["id"] for x in rows}) == 96, "duplicate item")
    dump(folder / "fresh-references.jsonl", rows)
    dump(folder / "fresh-votes.jsonl", history)
    stats = dict(
        summarize(history),
        unknown=sum(x["facts"] is None for x in rows),
        facts=sum(len(x["facts"] or []) for x in rows),
    )
    (folder / "fresh-agreement.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    assemble(*map(Path, sys.argv[1:]))
