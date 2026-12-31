"""Score predictions against reference facts.

Usage:
  python3 -B score.py REFERENCE.jsonl PREDICTIONS.jsonl [OTHER.jsonl]

Reference rows need id, family and facts.

Each prediction line is {"id": ..., "facts": [{"s": ..., "p": "p1", "o": ...}]}.
A passage with no line counts as an empty answer and is reported as missing.
With two files the paired difference (first minus second) is also reported.

Two matchers are reported side by side:
  exact    directed triple with identical subject and object strings
  relaxed  same property and direction, each endpoint sharing at least half of its words
           with the reference endpoint (token Jaccard >= 0.5), matched one to one
Intervals resample whole families, 2,000 draws, fixed seed.
"""
import collections
import random
import re
import sys
import unicodedata

import rows

ARTICLES = {"the", "a", "an"}


def tokens(text):
    text = unicodedata.normalize("NFKC", str(text)).casefold()
    found = [t for t in re.findall(r"[^\W_]+", text) if t not in ARTICLES]
    return frozenset(found) or frozenset([text.strip()])


def similarity(a, b):
    a, b = tokens(a), tokens(b)
    return len(a & b) / len(a | b)


def unique(facts):
    seen, out = set(), []
    for f in facts:
        key = (f["s"], f["p"], f["o"])
        if key not in seen:
            seen.add(key)
            out.append(key)
    return out


def match(pred, gold, relaxed):
    """Return the number of one-to-one matches between predicted and reference triples."""
    pred, gold = list(pred), list(gold)
    hits = 0
    for triple in list(pred):
        if triple in gold:
            gold.remove(triple)
            pred.remove(triple)
            hits += 1
    if not relaxed:
        return hits
    pairs = []
    for i, (ps, pp, po) in enumerate(pred):
        for j, (gs, gp, go) in enumerate(gold):
            if pp != gp:
                continue
            s, o = similarity(ps, gs), similarity(po, go)
            if s >= 0.5 and o >= 0.5:
                pairs.append((s + o, i, j))
    used_p, used_g = set(), set()
    for _, i, j in sorted(pairs, reverse=True):
        if i not in used_p and j not in used_g:
            used_p.add(i)
            used_g.add(j)
            hits += 1
    return hits


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def per_family(reference, predictions, relaxed):
    counts = collections.defaultdict(lambda: [0, 0, 0])
    for r in reference:
        gold = unique(r["facts"])
        pred = unique(predictions.get(r["id"], []))
        tp = match(pred, gold, relaxed)
        c = counts[r["family"]]
        c[0] += tp
        c[1] += len(pred) - tp
        c[2] += len(gold) - tp
    return counts


def micro(counts, families):
    tp = sum(counts[f][0] for f in families)
    fp = sum(counts[f][1] for f in families)
    fn = sum(counts[f][2] for f in families)
    return tp, fp, fn, prf(tp, fp, fn)


def interval(values):
    values = sorted(values)
    return values[int(0.025 * len(values))], values[int(0.975 * len(values)) - 1]


def evaluate(reference, predictions):
    ids = [r["id"] for r in reference]
    if len(set(ids)) != len(ids) or set(predictions) - set(ids):
        raise ValueError("reference ids must be unique and cover every prediction")
    out = {}
    families = sorted({r["family"] for r in reference})
    rng = random.Random(0)
    draws = [[rng.choice(families) for _ in families] for _ in range(2000)]
    for name, relaxed in (("exact", False), ("relaxed", True)):
        counts = per_family(reference, predictions, relaxed)
        tp, fp, fn, (p, r, f) = micro(counts, families)
        defined = [prf(*counts[fam])[2] for fam in families if sum(counts[fam])]
        low, high = interval([micro(counts, d)[3][2] for d in draws])
        out[name] = {"tp": tp, "fp": fp, "fn": fn, "precision": p, "recall": r, "f1": f,
                     "family_f1": sum(defined) / len(defined) if defined else 0.0,
                     "f1_low": low, "f1_high": high, "_counts": counts}
    empties = [r for r in reference if not r["facts"]]
    out["empty_correct"] = sum(not predictions.get(r["id"]) for r in empties)
    out["empty_total"] = len(empties)
    out["missing"] = sum(r["id"] not in predictions for r in reference)
    out["_draws"] = draws
    return out


def paired(a, b, name):
    diffs = [micro(a[name]["_counts"], d)[3][2] - micro(b[name]["_counts"], d)[3][2] for d in a["_draws"]]
    low, high = interval(diffs)
    return a[name]["f1"] - b[name]["f1"], low, high


def f1(reference, predictions):
    """Relaxed F1 without intervals."""
    counts = per_family(reference, predictions, True)
    return micro(counts, list(counts))[3][2]


def predictions(path):
    out = {}
    for row in rows.load(path):
        if row["id"] in out:
            raise ValueError(f"two predictions for {row['id']}")
        if not isinstance(row.get("facts"), list):
            raise ValueError(f"{row['id']}: expected a list of facts, as predict.py writes")
        out[row["id"]] = row["facts"]
    return out


def report(label, result):
    print(f"\n{label}")
    for name in ("exact", "relaxed"):
        m = result[name]
        print(f"  {name:8} TP {m['tp']:4} FP {m['fp']:4} FN {m['fn']:4}  "
              f"P {100*m['precision']:5.1f}  R {100*m['recall']:5.1f}  F1 {100*m['f1']:5.1f} "
              f"[{100*m['f1_low']:.1f}, {100*m['f1_high']:.1f}]  family F1 {100*m['family_f1']:5.1f}")
    print(f"  empty passages left empty {result['empty_correct']}/{result['empty_total']}, "
          f"passages without a prediction line {result['missing']}")


def main():
    if len(sys.argv) not in (3, 4):
        sys.exit(__doc__)
    reference, results = rows.load(sys.argv[1]), []
    for path in sys.argv[2:]:
        results.append(evaluate(reference, predictions(path)))
        report(path, results[-1])
    if len(results) == 2:
        for name in ("exact", "relaxed"):
            d, low, high = paired(*results, name)
            print(f"\npaired {name} F1 difference, first minus second: "
                  f"{100*d:+.1f} [{100*low:+.1f}, {100*high:+.1f}]")


if __name__ == "__main__":
    main()
