"""Blind freeze and score. Reference triples are only joined after proposal generation."""

import hashlib
import math
import json
from pathlib import Path
import random
import re
import sys
from collections import Counter, defaultdict

from confidence import probability, select, sigmoid
from exclusions import check, lines, sha
from holdout import DEV, TEST
from prepare import dump
from spans import phrases
from verifier import MODELS

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rhf"))
from natural import propose as legacy

SYSTEMS = MODELS + ("union",)


def load(folder, split, model, proposals=None):
    rows = []
    items = lines(folder / f"{split}-references.jsonl")
    pred = lines(folder / (proposals or f"{split}-proposals.jsonl"))
    for x, z in zip(items, pred, strict=True):
        check(x["id"] == z["id"] and x["split"] == split, "row mismatch")
        check(
            hashlib.sha256(x["text"].encode()).hexdigest() == z["text_hash"],
            "changed passage",
        )
        check(x["facts"] is not None, "unresolved reference, report before scoring")
        keys = [tuple(c["triple"]) for c in z["candidates"]]
        check(len(set(keys)) == len(keys), "duplicate proposal")
        check(
            all(
                math.isfinite(c[k])
                for c in z["candidates"]
                for k in ("forward", "reverse")
            ),
            "invalid verifier result",
        )
        truth = {(f["s"], int(f["p"][1:]), f["o"]) for f in x["facts"]}
        cands = [c for c in z["candidates"] if model == "union" or model in c["models"]]
        failed = (
            all(info["failed"] for info in z["stats"].values())
            if model == "union"
            else z["stats"][model]["failed"]
        )
        rows.append(
            dict(
                id=x["id"],
                failed=failed,
                family=x["family"],
                split=split,
                text=x["text"],
                truth=truth,
                candidates=cands,
                stats=z["stats"],
            )
        )
    families, size = (DEV, 15) if split == "validation" else (TEST, 12)
    check(
        Counter(x["family"] for x in rows) == {f: size for f in families},
        "wrong families",
    )
    check(len({x["id"] for x in rows}) == len(rows), "duplicate row")
    return rows


def reach(rows, names):
    result = Counter()
    for x in rows:
        options = set(names(x))
        result.update(documents=1, names=len(options))
        for s, _, o in x["truth"]:
            result.update(facts=1, both=int(s in options and o in options))
            for a in (s, o):
                if " " in a:
                    result.update(multiword=1, found=int(a in options))
    return dict(result)


def spans(rows):
    result = reach(
        rows, lambda x: [a for c in x["candidates"] for a in c["triple"][::2]]
    )
    result["directed_pairs"] = sum(
        (s, o) in {tuple(c["triple"][::2]) for c in x["candidates"]}
        for x in rows
        for s, _, o in x["truth"]
    )
    return result


def close_enough(a, b):
    # Boundary diagnostic only. At least half the tokens must overlap as a contiguous phrase.
    def tokens(value):
        return re.findall(r"\w+", value.casefold())

    short, long = sorted((tokens(a), tokens(b)), key=len)
    return bool(
        short
        and len(short) * 2 >= len(long)
        and any(
            long[i : i + len(short)] == short for i in range(len(long) - len(short) + 1)
        )
    )


def relaxed(pred, gold):
    # Maximum one-to-one bipartite matching.
    links = {
        a: [
            b
            for b in sorted(gold)
            if a[1] == b[1] and close_enough(a[0], b[0]) and close_enough(a[2], b[2])
        ]
        for a in sorted(pred)
    }
    matched = {}

    def visit(a, seen):
        for b in links[a]:
            if b not in seen:
                seen.add(b)
                if b not in matched or visit(matched[b], seen):
                    matched[b] = a
                    return True
        return False

    return sum(visit(a, set()) for a in links)


def rates(counts):
    hit, emitted, gold = counts
    return dict(
        tp=hit,
        fp=emitted - hit,
        fn=gold - hit,
        precision=hit / max(1, emitted),
        recall=hit / max(1, gold),
        f1=2 * hit / max(1, emitted + gold),
    )


def evaluate(rows, scores, cutoff):
    groups = defaultdict(lambda: [0, 0, 0])
    stats = Counter()
    for x, values in zip(rows, scores, strict=True):
        gold = x["truth"]
        pred = {
            tuple(c["triple"])
            for c, p in zip(x["candidates"], values, strict=True)
            if p >= cutoff
        }
        counts = groups[x["family"]]
        counts[0] += len(pred & gold)
        counts[1] += len(pred)
        counts[2] += len(gold)
        valid = not x.get("failed", False)
        stats.update(
            exact=int(valid and pred == gold),
            empty=int(not gold),
            correct_empty=int(valid and not gold and not pred),
            failures=int(not valid),
            emitted_documents=int(bool(pred)),
            relaxed=relaxed(pred, gold),
        )
    totals = list(map(sum, zip(*groups.values())))
    result = rates(totals)
    result.update(stats)
    result["relaxed_f1"] = 2 * stats["relaxed"] / max(1, sum(totals[1:]))
    result["families"] = {k: rates(v) for k, v in groups.items()}
    active = [rates(v)["f1"] for v in groups.values() if v[1] + v[2]]
    result["macro"] = sum(active) / max(1, len(active))
    result["defined"] = len(active)
    return result


def reliability(rows, scores):
    pairs = [
        (p, int(tuple(c["triple"]) in x["truth"]))
        for x, values in zip(rows, scores, strict=True)
        for c, p in zip(x["candidates"], values, strict=True)
    ]
    if not pairs:
        return None
    bins = []
    for lo, hi in zip(
        (0, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8), (0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.01)
    ):
        bucket = [(p, y) for p, y in pairs if lo <= p < hi]
        if bucket:
            bins.append(
                dict(
                    lower=lo,
                    count=len(bucket),
                    correct=sum(y for p, y in bucket),
                    mean=sum(p for p, y in bucket) / len(bucket),
                    observed=sum(y for p, y in bucket) / len(bucket),
                )
            )
    counts = defaultdict(Counter)
    for p, y in pairs:
        counts[p].update(n=1, hits=y)
    hits = total = 0
    area = 0.0
    for p in sorted(counts, reverse=True):
        hits += counts[p]["hits"]
        total += counts[p]["n"]
        area += counts[p]["hits"] * hits / total
    return dict(
        ap=area / hits if hits else None,
        brier=sum((p - y) ** 2 for p, y in pairs) / len(pairs),
        ece=sum(b["count"] * abs(b["mean"] - b["observed"]) for b in bins) / len(pairs),
        bins=bins,
    )


def interval(a, b):
    """Paired family resampling of F1 differences, conditioning on defined replicates."""
    rng = random.Random(42)
    families = sorted(a)
    results = []
    for _ in range(10000):
        sample = rng.choices(families, k=len(families))
        values = []
        for system in (a, b):
            tp, fp, fn = [sum(system[f][k] for f in sample) for k in ("tp", "fp", "fn")]
            if 2 * tp + fp + fn:
                values.append(2 * tp / (2 * tp + fp + fn))
        if len(values) == 2:
            results.append(values[0] - values[1])
    results.sort()
    return [results[int(p * len(results))] for p in (0.025, 0.975)] if results else None


def report(rows, model, config):
    raw = [[sigmoid(c["forward"]) for c in x["candidates"]] for x in rows]
    calibrated = [
        [probability(c, model, config["weights"]) for c in x["candidates"]]
        for x in rows
    ]
    prior = [[config["prior"] for _ in x["candidates"]] for x in rows]
    result = dict(
        reach=spans(rows),
        prior=reliability(rows, prior),
        raw=reliability(rows, raw),
        calibrated=reliability(rows, calibrated),
        accept_all=evaluate(rows, raw, 0),
        raw_half=evaluate(rows, raw, 0.5),
        filtered=evaluate(rows, calibrated, config["cutoff"]),
        precision_view=evaluate(rows, calibrated, 0.25),
    )
    result["delta_vs_all"] = interval(
        result["filtered"]["families"], result["accept_all"]["families"]
    )
    result["delta_vs_raw"] = interval(
        result["filtered"]["families"], result["raw_half"]["families"]
    )
    return result, calibrated


def signature(folder):
    files = [
        Path(__file__).with_name(k)
        for k in (
            "extract.py",
            "demonstrate.py",
            "copy.cpp",
            "evaluation_schema.py",
            "span_model.py",
            "spans.py",
            "verifier.py",
            "confidence.py",
            "evaluate.py",
            "compare_mentions.py",
            "package.py",
            "ai_review.py",
            "check_inputs.py",
            "frozen.sh",
            "holdout.py",
            "exclusions.py",
        )
    ]
    files += [
        folder / k
        for k in (
            "copy.so",
            "validation-proposals.jsonl",
            "validation-references.jsonl",
            "models.sha256",
            "inputs.sha256",
            "references.sha256",
        )
    ]
    return {f.name: sha(f) for f in files}


def run(folder, split):
    lock = folder / "freeze.json"
    check(not (folder / f"{split}-metrics.json").exists(), "results already exist")
    for line in (folder / "references.sha256").read_text().splitlines():
        value, name = line.split()
        check(
            Path(name).name == name and sha(folder / name) == value, "reference changed"
        )
    if split == "validation":
        check(not lock.exists(), "frozen already")
        fits = {m: select(load(folder, split, m), m) for m in SYSTEMS}
        primary = max(fits, key=lambda m: fits[m]["validation_f1"])
        with lock.open("x") as out:
            json.dump(
                dict(fits=fits, primary=primary, hashes=signature(folder)),
                out,
                indent=2,
            )
        lock.chmod(0o400)
    else:
        check(split == "test", "bad split")
        cfg = json.loads(lock.read_text())
        check(cfg["hashes"] == signature(folder), "configuration changed")
        fits, primary = cfg["fits"], cfg["primary"]
    results = dict(primary=primary)
    for model in SYSTEMS:
        rows = load(folder, split, model)
        results[model], scores = report(rows, model, fits[model])
        if model == primary:
            results["legacy"] = reach(rows, lambda x: legacy(x["text"]))
            results["index"] = reach(rows, lambda x: phrases(x["text"]))
            results["failures"] = {
                m: dict(
                    Counter(
                        k
                        for x in rows
                        for k, yes in {
                            "capped": x["stats"][m]["capped"],
                            "rejected_lines": x["stats"][m]["rejected"] > 0,
                            "empty_output": not x["stats"][m]["accepted"],
                        }.items()
                        if yes
                    )
                )
                for m in MODELS
            }
        dump(
            folder / f"{split}-{model}-decisions.jsonl",
            (
                dict(
                    id=x["id"],
                    candidates=[
                        dict(c, confidence=p, keep=p >= fits[model]["cutoff"])
                        for c, p in zip(x["candidates"], values, strict=True)
                    ],
                )
                for x, values in zip(rows, scores, strict=True)
            ),
        )
        print(
            model,
            fits[model]["cutoff"],
            [
                round(results[model][k]["f1"], 4)
                for k in ("accept_all", "raw_half", "filtered")
            ],
        )
    print("primary", primary)
    (folder / f"{split}-metrics.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2])
