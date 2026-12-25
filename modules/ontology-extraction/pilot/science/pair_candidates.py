"""Recombine GLiNER2 role spans, preserving native relation proposals and provenance."""

from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
import sys

from evaluation_schema import PROPERTIES
from pair_schema import FRESH
from exclusions import lines, check
from package import evidence
from spans import parse, expand, clean

SCHEMAS = {**PROPERTIES, **FRESH}
ADDED_PER_PROPERTY = 2


def mentions(text, typed):
    index = defaultdict(dict)
    for label, records in typed.items():
        for rec in records:
            name = expand(text, clean(rec["text"]))
            if not name or not re.search(r"\w", name) or name not in text:
                continue
            index[label][name] = max(index[label].get(name, 0.0), rec["confidence"])
    return index


def describe(row, record):
    text = row["text"]
    props = SCHEMAS[row["family"]]
    check(record["id"] == row["id"], "misaligned spans")
    index = mentions(text, record["typed"])
    native = {}
    for line, views in record["scores"].items():
        links, _ = parse(text, props, dict(raw=line))
        for key in links:
            entry = native.setdefault(key, {})
            for view, score in views.items():
                entry[view] = max(entry.get(view, 0), score)
    results = {}
    counts = []
    for k, prop in enumerate(props, 1):
        left, verb, right = prop.split("|")
        head, tail = index[left].copy(), index[right].copy()
        for (s, p, o), views in native.items():
            if k != p:
                continue
            strength = 0.55 * max(views.values())
            head[s] = max(head.get(s, 0), strength)
            tail[o] = max(tail.get(o, 0), strength)
        extra = []
        for s, hs in head.items():
            for o, ts in tail.items():
                if s.casefold() == o.casefold() and (s, k, o) not in native:
                    continue
                try:
                    loc = evidence(text, s, o)
                except ValueError:
                    continue
                a, b = sorted([loc["subject"], loc["object"]])
                gap = text[a[1] : b[0]]
                across = bool(re.search(r"[.!?] +(?=[A-Z(\d])", gap))
                proximity = 1 / (1 + len(gap) / 120)
                rank = math.sqrt(hs * ts) * proximity * (0.55 if across else 1)
                key = s, k, o
                candidate = dict(
                    triple=key,
                    evidence=loc,
                    span_scores=native.get(key, {}),
                    domain=index[left].get(s, 0),
                    range=index[right].get(o, 0),
                    across=across,
                    gap=len(gap),
                    rank=rank,
                )
                if key in native:
                    results[key] = candidate
                else:
                    extra.append(candidate)
        counts.append(len(extra))
        for c in sorted(extra, key=lambda x: (-x["rank"], x["triple"]))[
            :ADDED_PER_PROPERTY
        ]:
            results[c["triple"]] = c
    check(native.keys() <= results.keys(), "native proposal lost")
    ordered = []
    for i, key in enumerate(sorted(results)):
        ordered.append(dict(cid=f"{row['id']}-{i:03}", **results[key]))
    return dict(
        id=row["id"],
        family=row["family"],
        text_hash=hashlib.sha256(text.encode()).hexdigest(),
        possible_extras=counts,
        candidates=ordered,
    )


def run(folder, split, assets):
    from verifier import Support

    nli = Support(assets / "nli")
    with (folder / f"{split}-candidates.jsonl").open("x") as out:
        for x, z in zip(
            lines(folder / f"{split}.jsonl"),
            lines(folder / f"{split}-spans.jsonl"),
            strict=True,
        ):
            result = describe(x, z)
            for c in result["candidates"]:
                s, k, o = c["triple"]
                _, verb, _ = SCHEMAS[x["family"]][k - 1].split("|")
                c["forward"], c["reverse"] = nli.margins(
                    c["evidence"]["quote"], s, verb, o
                )
            print(json.dumps(result), file=out, flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))
