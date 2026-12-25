"""Score one infer.py output: python score.py INPUT OUTPUT (prints a JSON report)."""
import json
import sys

from infer import (MODES, check_facts, load_items, make_header, plan, read_output, sha,
                   verify_output)

NOTES = [
    "Triples are directed (s, p, o), compared as exact strings and deduplicated per item.",
    "before = union of facts from valid calls; after = those with a grounded quote.",
    "Primary: before.micro.f1 with one call per item, on confirmation items without a pair.",
    "Grounded: e is in the text and s and o are in e. This is a substring test, not entailment.",
    "Invalid and missing calls add no facts; their gold facts still count as false negatives.",
    "An item with an invalid or missing call is never exact or a correct empty.",
    "F1 is null (undefined) without any gold or predicted facts.",
    "macro_family_f1 is the unweighted mean over families with a defined F1; "
    "undefined_families counts the rest, including families without labeled items.",
    "correct_empties: valid items with no gold and no predicted facts, counted separately before "
    "and after. They add no true positives, but do count as exact items.",
    "Items without gold facts (unknown) are not scored; unlabeled_items counts them.",
    "Top-level metrics cover all items; ordinary covers only items without a pair.",
    "pairs: two items with the same text but different schemas; correct only if both are exact.",
    "grounding_transitions: exact items before versus after the grounding filter, not pairs.",
]


def triple(fact):
    return fact["s"], fact["p"], fact["o"]


def grounded(fact, text):
    return fact["e"] in text and fact["s"] in fact["e"] and fact["o"] in fact["e"]


def load_gold(item):
    if "facts" not in item:
        return None
    try:
        facts = check_facts({"facts": item["facts"]}, item["schema"])
    except ValueError as e:
        sys.exit(f"gold for {item['id']!r}: {e}")
    seen = set()
    for fact in facts:
        if not grounded(fact, item["text"]):
            sys.exit(f"gold for {item['id']!r}: e is not in the text or lacks s or o: {fact}")
        if triple(fact) in seen:
            sys.exit(f"gold for {item['id']!r}: duplicate triple: {fact}")
        seen.add(triple(fact))
    return facts


def compare(predicted, gold, complete):
    pairs = {(s, o) for s, _, o in gold}
    fp = sorted(predicted - gold)
    return {"tp": len(predicted & gold), "fp": fp, "fn": sorted(gold - predicted),
            "reversed": sum((o, p, s) in gold for s, p, o in fp),
            "wrong_property": sum((s, o) in pairs for s, _, o in fp),
            "exact": complete and predicted == gold,
            "correct_empty": complete and not predicted and not gold}


def score_item(item, mode, records):
    found = [records.get((item["id"], c["call"])) for c in plan(item, mode)]
    present = [r for r in found if r]
    errors = [{"call": r["call"], "error": r["error"]} for r in present if r["error"]]
    facts = [f for r in present if not r["error"] for f in r["facts"]]
    before = {triple(f) for f in facts}
    after = {triple(f) for f in facts if grounded(f, item["text"])}
    gold = load_gold(item)
    row = {"id": item["id"], "family": item["family"], "split": item["split"],
           "pair": item.get("pair"), "text_sha256": sha(item["text"]),
           "schema_sha256": sha(json.dumps(item["schema"], sort_keys=True)),
           "labeled": gold is not None, "expected_calls": len(found),
           "missing_calls": len(found) - len(present), "invalid_calls": errors,
           "complete": len(present) == len(found) and not errors,
           "facts": len(facts), "unique_before": len(before), "unique_after": len(after),
           "prompt_tokens": sum(r["prompt_tokens"] or 0 for r in present),
           "output_tokens": sum(r["output_tokens"] or 0 for r in present),
           "latency_s": round(sum(r["latency_s"] for r in present), 3)}
    if gold is not None:
        gold_set = {triple(f) for f in gold}
        row["before"] = compare(before, gold_set, row["complete"])
        row["after"] = compare(after, gold_set, row["complete"])
    return row


def prf(rows, stage):
    tp = sum(r[stage]["tp"] for r in rows)
    fp = sum(len(r[stage]["fp"]) for r in rows)
    fn = sum(len(r[stage]["fn"]) for r in rows)
    return {"tp": tp, "fp": fp, "fn": fn, "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn) if tp + fn else None,
            "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None,
            "correct_empties": sum(r[stage]["correct_empty"] for r in rows)}


def pair_summary(rows):
    groups = {}
    for r in rows:
        if r["pair"] is not None:
            groups.setdefault(r["pair"], []).append(r)
    for pair, members in groups.items():
        ids = [r["id"] for r in members]
        if len(members) != 2:
            sys.exit(f"pair {pair!r}: expected 2 items, found {len(members)}: {ids}")
        if not all(r["labeled"] for r in members):
            sys.exit(f"pair {pair!r}: both items need gold facts: {ids}")
        if members[0]["split"] != members[1]["split"]:
            sys.exit(f"pair {pair!r}: splits differ: {ids}")
        if members[0]["text_sha256"] != members[1]["text_sha256"]:
            sys.exit(f"pair {pair!r}: texts differ: {ids}")
        if members[0]["schema_sha256"] == members[1]["schema_sha256"]:
            sys.exit(f"pair {pair!r}: schemas are identical: {ids}")
    result = {"pair_count": len(groups)}
    for stage in ("before", "after"):
        correct = [p for p, members in groups.items() if all(r[stage]["exact"] for r in members)]
        result[stage] = {"correct": len(correct), "correct_pairs": correct}
    return result


def summarize(rows):
    return {**metrics(rows), "ordinary": metrics([r for r in rows if r["pair"] is None]),
            "pairs": pair_summary(rows)}


def metrics(rows):
    labeled = [r for r in rows if r["labeled"]]
    expected = sum(r["expected_calls"] for r in rows)
    invalid = sum(len(r["invalid_calls"]) for r in rows)
    missing = sum(r["missing_calls"] for r in rows)
    result = {
        "items": len(rows), "scored_items": len(labeled),
        "unlabeled_items": len(rows) - len(labeled),
        "incomplete_items": sum(not r["complete"] for r in rows),
        "calls": {"expected": expected, "valid": expected - invalid - missing,
                  "invalid": invalid, "missing": missing},
        "duplicate_facts_removed": sum(r["facts"] - r["unique_before"] for r in rows),
        "ungrounded_facts_removed": sum(r["unique_before"] - r["unique_after"] for r in rows),
        "prompt_tokens": sum(r["prompt_tokens"] for r in rows),
        "output_tokens": sum(r["output_tokens"] for r in rows),
        "latency_s": round(sum(r["latency_s"] for r in rows), 3)}
    if not labeled:
        return result
    families = sorted({r["family"] for r in rows})
    for stage in ("before", "after"):
        by_family = {f: prf([r for r in labeled if r["family"] == f], stage) for f in families}
        defined = [v["f1"] for v in by_family.values() if v["f1"] is not None]
        exact = sum(r[stage]["exact"] for r in labeled)
        result[stage] = {
            "micro": prf(labeled, stage),
            "macro_family_f1": sum(defined) / len(defined) if defined else None,
            "undefined_families": len(families) - len(defined),
            "exact_items": exact, "exact_rate": exact / len(labeled),
            "fp_reversed": sum(r[stage]["reversed"] for r in labeled),
            "fp_wrong_property": sum(r[stage]["wrong_property"] for r in labeled),
            "by_family": by_family}
    changes = [(r["before"]["exact"], r["after"]["exact"]) for r in labeled]
    result["grounding_transitions"] = {
        "both": changes.count((True, True)), "before_only": changes.count((True, False)),
        "after_only": changes.count((False, True)), "neither": changes.count((False, False))}
    return result


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: python score.py INPUT OUTPUT")
    items = load_items(sys.argv[1])
    header, records, _ = read_output(sys.argv[2])
    mode = header.get("mode")
    if mode not in MODES:
        sys.exit(f"{sys.argv[2]}: unknown mode {mode!r}")
    calls = [c for item in items for c in plan(item, mode)]
    verify_output(sys.argv[2], header, make_header(items, mode, header.get("digest")), records, calls)
    rows = [score_item(item, mode, records) for item in items]
    splits = sorted({r["split"] for r in rows})
    report = {"mode": mode, "model": header["model"], "digest": header["digest"],
              "input_sha256": header["input_sha256"],
              "gold_sha256": sha([[i["id"], i.get("facts")] for i in items]),
              "notes": NOTES, "all": summarize(rows),
              "by_split": {s: summarize([r for r in rows if r["split"] == s]) for s in splits},
              "per_item": rows}
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
