#!/usr/bin/env python3
"""Measure agreement on the doubly annotated confirmation items, before adjudication.

Usage: python agreement.py JOINED_JSONL    (written by assignments.py validate ... --join)

Prints only counts and scores as JSON: no annotators, item ids, families, sources,
passages or facts. Errors in the file are reported by line number only.
"""
import json
import sys
from collections import Counter

DECISION_PAIRS = ("empty/empty", "empty/facts", "empty/unknown",
                  "facts/facts", "facts/unknown", "unknown/unknown")
NOTES = [
    "Triples are directed (s, p, o), compared as exact strings. Evidence quotes are not compared.",
    "f1 = 2 * matched / (2 * matched + unmatched); null if nobody recorded a triple.",
    "triples is the main result: unknown adds no triples, so the other person's facts are unmatched.",
    "triples_without_unknown leaves out properties that either person marked unknown.",
    "decision_pairs counts properties by both decisions, without regard to who made which.",
    "unknown_empty_disagreements: one person chose unknown, the other confirmed empty.",
]


def read_view(annotation, schema):
    """Return one person's decisions and triples; both must be complete and consistent."""
    decisions = annotation["decisions"]
    triples = {(f["s"], f["p"], f["o"]) for f in annotation["facts"]}
    if (set(decisions) != set(schema)
            or any(d not in ("facts", "empty", "unknown") for d in decisions.values())
            or {p for _, p, _ in triples} != {p for p, d in decisions.items() if d == "facts"}):
        raise ValueError
    return decisions, triples


def load(path):
    """Return the view pairs of doubly annotated items and the number of single items."""
    ids, families, pairs, singles = set(), Counter(), [], 0
    with open(path, encoding="utf-8-sig") as lines:
        for n, line in enumerate(lines, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                annotations = record["annotations"]
                views = [read_view(a, record["schema"]) for a in annotations]
                people = {a["annotator"] for a in annotations}
                if record["id"] in ids or len(views) not in (1, 2) or len(people) != len(views):
                    raise ValueError
                ids.add(record["id"])
                if len(views) == 1:
                    singles += 1
                    continue
                if record["split"] != "confirm":
                    raise ValueError
                families[record["family"]] += 1
                pairs.append(views)
            except (ValueError, KeyError, TypeError, AttributeError):
                raise ValueError(f"line {n}: not a valid, unique joined record") from None
    if list(families.values()) != [2] * 10:
        raise ValueError("need 2 doubly annotated confirmation items in each of 10 families")
    return pairs, singles


def triple_f1(pairs):
    matched = sum(len(a & b) for a, b in pairs)
    unmatched = sum(len(a ^ b) for a, b in pairs)
    total = 2 * matched + unmatched
    return {"matched": matched, "unmatched": unmatched, "f1": 2 * matched / total if total else None}


def measure(pairs):
    counts, known = Counter(), []
    for (dec_a, triples_a), (dec_b, triples_b) in pairs:
        counts.update("/".join(sorted((dec_a[p], dec_b[p]))) for p in dec_a)
        unknown = {p for p in dec_a if "unknown" in (dec_a[p], dec_b[p])}
        known.append([{t for t in triples if t[1] not in unknown} for triples in (triples_a, triples_b)])
    return {"items": len(pairs), "properties": sum(counts.values()),
            "triples": triple_f1([(a, b) for (_, a), (_, b) in pairs]),
            "triples_without_unknown": triple_f1(known),
            "unknown_empty_disagreements": counts["empty/unknown"],
            "decision_pairs": {name: counts[name] for name in DECISION_PAIRS}}


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: python agreement.py JOINED_JSONL")
    try:
        pairs, singles = load(sys.argv[1])
    except (ValueError, OSError) as err:
        sys.exit(f"error: {err}")
    print(json.dumps({**measure(pairs), "single_items_excluded": singles, "notes": NOTES}, indent=2))


if __name__ == "__main__":
    main()
