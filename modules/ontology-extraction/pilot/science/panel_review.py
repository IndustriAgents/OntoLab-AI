"""Reconcile a blind AI training audit without modifying the original corpus or human packets."""

from collections import Counter
import json
from pathlib import Path
import sys

from exclusions import lines, check
from package import grounded, targets
from prepare import dump

ROLES = ("opus", "fable", "astra")


def canonical(row, vote):
    if vote is None:
        return None
    grounded(row, vote)
    return tuple(sorted(map(tuple, vote)))


def majority(row, votes):
    """Require two matching complete sets. Unknown and invalid sets cannot supply a vote."""
    counts = Counter()
    invalid = []
    check(set(votes) == set(ROLES), "incomplete panel")
    for role, value in votes.items():
        try:
            label = canonical(row, value)
        except (ValueError, TypeError):
            invalid.append(role)
            continue
        if label is not None:
            counts[label] += 1
    for label, count in counts.items():
        if count >= 2:
            return [list(t) for t in label], count, invalid
    return None, 0, invalid


def reconcile(corpus, folder, panel):
    training = {x["id"]: x for x in lines(corpus / "train.jsonl")}
    check(
        len(training) == 500
        and all(
            x["split"] == "train" and x["human_reviewed"] is False
            for x in training.values()
        ),
        "expected machine training split",
    )
    audit = {
        f"a{i:03}": x
        for i, x in enumerate(lines(folder / "ai-audit.jsonl"))
        if x["quarantine"]
    }
    votes = {}
    for role in ROLES:
        votes[role] = json.loads(
            (panel / (role + ".json"))
            .read_text()
            .strip()
            .removeprefix("```json")
            .removesuffix("```")
        )
        check(votes[role].keys() == audit.keys(), "wrong set of reviewed items")
        prompt = (panel / (role + ".txt")).read_text()
        items = json.loads(prompt.splitlines()[-1])
        check(
            len(items) == len(audit) and {x[0] for x in items} == set(audit),
            "wrong task set",
        )
        for k, text, schema, a, b in items:
            info = audit[k]
            row = training[info["id"]]
            check(
                text == row["text"]
                and schema
                == [
                    "|".join([p["domain"], p["definition"], p["range"]])
                    for p in row["schema"].values()
                ],
                "review passage or property mismatch",
            )
            check(
                {canonical(row, a), canonical(row, b)}
                == {canonical(row, info["first"]), canonical(row, info["second"])},
                "alternative mismatch",
            )
    trail, summary = [], Counter()
    for k, item in audit.items():
        row = training[item["id"]]
        proposed = {role: v[k] for role, v in votes.items()}
        final, n, invalid = majority(row, proposed)
        if final is None:
            outcome = "unknown"
            del training[item["id"]]
        else:
            outcome = "confirmed" if sorted(item["first"]) == final else "revised"
            training[item["id"]] = dict(
                row, facts=grounded(row, final), label_source="ai-panel"
            )
            summary["unanimous"] += int(n == 3)
        summary[outcome] += 1
        summary["invalid_votes"] += len(invalid)
        trail.append(
            dict(
                id=item["id"],
                key=k,
                votes=proposed,
                invalid=invalid,
                count=n,
                final=final,
                outcome=outcome,
                human_reviewed=False,
            )
        )
    result = list(training.values())
    check(len(result) + summary["unknown"] == 500, "missing outcome")
    check(len({x["source"] for x in result}) == len(result), "duplicate document")
    for split in ("validation", "test"):
        check(
            {
                x["source"] for x in lines(corpus / (split + "-reserved.jsonl"))
            }.isdisjoint(x["source"] for x in result),
            "evaluation overlap",
        )
    links = [target for x in result for target in targets(x)]
    summary.update(
        items=len(result),
        families=len({x["family"] for x in result}),
        targets=len(links),
        facts=sum(len(x["facts"]) for x in result),
        empty=sum(not x["facts"] for x in result),
    )
    dump(folder / "panel-review.jsonl", trail)
    dump(folder / "panel-unknown.jsonl", (x for x in trail if x["final"] is None))
    dump(folder / "train-panel.jsonl", result)
    dump(folder / "targets-panel.jsonl", links)
    (folder / "panel-summary.json").write_text(json.dumps(summary, indent=2))
    print(summary)


if __name__ == "__main__":
    reconcile(*map(Path, sys.argv[1:]))
