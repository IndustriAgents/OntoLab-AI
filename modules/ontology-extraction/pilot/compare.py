"""Compare the three infer.py modes on one gold-labeled input, for local review.

python compare.py INPUT.jsonl SINGLE.jsonl REPEATED.jsonl GROUPED.jsonl  (Markdown on stdout)
All items must be from one split.
"""
import json
import random
import statistics
import sys
from collections import Counter

import infer
import score

STAGES = ("before", "after")
RESAMPLES = 2000
CONTRASTS = (("repeated", "single"), ("grouped", "single"), ("grouped", "repeated"))
SPLIT_LABELS = {"machine": "Machine-only pooled rows", "explore": "Exploration rows",
                "diagnostic": "Diagnostic rows"}


def load(label, path, reader):
    """Return reader(path), or exit with a message that shows the label instead of the path."""
    try:
        return reader(path)
    except SystemExit as e:
        message = label + str(e).removeprefix(path)
    except (OSError, ValueError, KeyError, TypeError) as e:
        message = f"{label}: cannot be read ({type(e).__name__})"
    sys.exit(message)


def scope(items):
    """Return the report line about the evaluated split, or exit if there is not exactly one."""
    splits = sorted({item["split"] for item in items})
    if len(splits) != 1:
        sys.exit(f"input: expected one split, found {splits}; evaluate each split separately")
    if splits == ["confirm"]:
        return "- Split: confirm only; no rows from other splits."
    label = SPLIT_LABELS.get(splits[0], "Unrecognized split")
    return (f"- Split: {code(splits[0])} only. **{label}, not a confirm result**; "
            "the primary metric in score.py is for confirm only.")


def check_record(label, call, record):
    where = f"{label}: call {call['call']} of {call['id']!r}"
    if record is None:
        sys.exit(f"{where} is missing")
    properties = list(call["item"]["schema"])
    if (record.get("cap"), record.get("properties")) != (call["cap"], properties):
        sys.exit(f"{where} does not match the plan")
    if not record.get("error"):
        try:
            infer.check_facts({"facts": record.get("facts")}, properties)
        except ValueError as e:
            sys.exit(f"{where} has bad facts: {e}")


def score_row(item, mode, records):
    """Return the unchanged score.py row plus in-memory "probe" data for object_probe."""
    row = score.score_item(item, mode, records)
    found = [records.get((item["id"], c["call"])) for c in infer.plan(item, mode)]
    row["probe"] = {"schema": item["schema"], "gold": item["facts"],
                    "found": [f for r in found if r and not r.get("error") for f in r["facts"]]}
    return row


def load_rows(items, paths):
    """Return (digest, {mode: scored rows}); all rows are in input order."""
    outputs = {m: load(f"{m} output", p, infer.read_output) for m, p in zip(infer.MODES, paths)}
    digest, rows = outputs["single"][0].get("digest"), {}
    if not isinstance(digest, str) or not digest:
        sys.exit("single output: no model digest")
    for mode, (header, records, _) in outputs.items():
        label = f"{mode} output"
        calls = [c for item in items for c in infer.plan(item, mode)]
        # One input and one digest for all modes, so this also rejects cross-mode mismatches.
        infer.verify_output(label, header, infer.make_header(items, mode, digest), records, calls)
        for call in calls:
            check_record(label, call, records.get((call["id"], call["call"])))
        rows[mode] = [score_row(item, mode, records) for item in items]
    return digest, rows


def schema_types(schema):
    return {p: {k: v for k, v in spec.items() if k != "definition"} for p, spec in schema.items()}


def object_probe(scored):
    """Return ({eligible pair: matched}, Counter of exclusion reasons) for one mode.

    Call score.pair_summary first: it exits unless each pair has two views with the same text.
    """
    groups, matched, excluded = {}, {}, Counter()
    for row in scored:
        groups.setdefault(row["pair"], []).append(row)
    for pair, views in groups.items():
        a, b = (row["probe"]["schema"] for row in views)
        if schema_types(a) != schema_types(b):
            excluded["property keys or types differ"] += 1
            continue
        changed = [p for p in a if a[p] != b[p]]
        if len(changed) != 1:
            excluded["not exactly one changed definition"] += 1
            continue
        gold, found = ([{f["o"] for f in row["probe"][source] if f["p"] == changed[0]}
                        for row in views] for source in ("gold", "found"))
        if not all(gold) or gold[0] == gold[1]:
            excluded["gold object sets empty or equal"] += 1
            continue
        matched[pair] = found == gold and all(row["complete"] for row in views)
    return matched, excluded


def pooled_f1(counts):
    tp = sum(c["tp"] for c in counts)
    wrong = sum(c["fp"] + c["fn"] for c in counts)
    return 2 * tp / (2 * tp + wrong) if tp + wrong else None


def bootstrap(rows):
    """Percentile intervals for micro F1 differences; all modes share the same family draws."""
    families = sorted({r["family"] for r in rows["single"]})
    rng = random.Random(0)
    draws = [rng.choices(families, k=len(families)) for _ in range(RESAMPLES)]
    result = []
    for stage in STAGES:
        f1 = {}
        for mode, scored in rows.items():
            counts = {f: score.prf([r for r in scored if r["family"] == f], stage) for f in families}
            f1[mode] = [pooled_f1([counts[f] for f in draw]) for draw in [families, *draws]]
        for a, b in CONTRASTS:
            observed, *resampled = [None if None in (x, y) else x - y for x, y in zip(f1[a], f1[b])]
            defined = [d for d in resampled if d is not None]
            interval = "n/a"
            if len(families) > 1 and len(defined) > 1:
                cuts = statistics.quantiles(defined, n=40, method="inclusive")
                interval = f"{cuts[0]:+.3f} to {cuts[-1]:+.3f}"
            result.append([f"{a} - {b}", stage, "n/a" if observed is None else f"{observed:+.3f}",
                           interval, RESAMPLES - len(defined)])
    return result


def num(value):
    return "n/a" if value is None else f"{value:.3f}"


def ratio(count, total):
    return f"{count}/{total}" if total else "n/a"


def code(value):
    """Data as JSON in a code span; escapes keep it on one line and inside its table cell."""
    text = json.dumps(value, ensure_ascii=False)
    return "`" + text.replace("`", "\\u0060").replace("|", "\\u007c") + "`"


def table(head, body):
    return ["", *("| " + " | ".join(map(str, row)) + " |"
                  for row in [head, ["---"] * len(head), *body]), ""]


def disagreements(rows):
    lines = []
    for views in zip(*rows.values()):  # one item, one row per mode
        found = []
        for mode, row in zip(rows, views):
            before, after = ((row[s]["fp"], row[s]["fn"]) for s in STAGES)
            if not any(before + after):
                continue
            stages = {"before": before, "after": after}
            if before == after:
                stages = {"before and after": before}
            for stage, (fp, fn) in stages.items():
                parts = [f"{name} " + ", ".join(map(code, triples))
                         for name, triples in (("FP", fp), ("FN", fn)) if triples]
                found.append(f"  - {mode} {stage}: {'; '.join(parts) or 'none'}")
        if found:
            pair = "" if views[0]["pair"] is None else f" (pair {code(views[0]['pair'])})"
            lines += [f"- {code(views[0]['id'])}{pair}", *found]
    return [*(lines or ["None."]), ""]


def primary(ordinary):
    """Return the report section on ordinary items, or a short note if there are none."""
    out = ["", "## Primary: ordinary items", ""]
    if not ordinary["single"]:
        return [*out, "Skipped: no ordinary items, so there is no primary comparison.", ""]
    stats = {m: score.metrics(scored) for m, scored in ordinary.items()}
    n, families = len(ordinary["single"]), Counter(r["family"] for r in ordinary["single"])
    empty = sum(not r["before"]["tp"] and not r["before"]["fn"] for r in ordinary["single"])

    out += ["The primary figure is micro F1 before grounding. Macro F1 is the mean over families "
            "with a defined F1."]
    body = []
    for mode, s in stats.items():
        for stage in STAGES:
            m = s[stage]["micro"]
            body.append([mode, stage, num(m["precision"]), num(m["recall"]), num(m["f1"]),
                         num(s[stage]["macro_family_f1"]), m["tp"], m["fp"], m["fn"],
                         ratio(s[stage]["exact_items"], n), ratio(m["correct_empties"], empty)])
    out += table(["Mode", "Grounding", "Precision", "Recall", "Micro F1", "Family macro F1",
                  "TP", "FP", "FN", "Exact items", "Correct empties"], body)

    out += ["### F1 per family (before / after grounding)"]
    body = []
    for f in sorted(families):
        cells = {m: [s[stage]["by_family"][f] for stage in STAGES] for m, s in stats.items()}
        gold = cells["single"][0]["tp"] + cells["single"][0]["fn"]
        body.append([code(f), families[f], gold,
                     *(" / ".join(num(c["f1"]) for c in cells[m]) for m in cells)])
    out += table(["Family", "Items", "Gold facts", *stats], body)

    out += ["### Micro F1 differences", "",
            f"Bootstrap over {len(families)} families, {RESAMPLES} draws shared by all modes, fixed "
            "seed. Descriptive only: with a small sample this is not a significance test."]
    return out + table(["Difference", "Grounding", "Observed", "2.5% to 97.5%", "Undefined draws"],
                       bootstrap(ordinary))


def report(paths):
    items = load("input", paths[0], infer.load_items)
    split_line = scope(items)
    unlabeled = [item["id"] for item in items if "facts" not in item]
    if unlabeled:
        sys.exit(f"input: items without gold facts: {unlabeled}")
    digest, rows = load_rows(items, paths[1:])
    ordinary = {m: [r for r in scored if r["pair"] is None] for m, scored in rows.items()}
    paired = {m: [r for r in scored if r["pair"] is not None] for m, scored in rows.items()}
    groups = {"ordinary": ordinary, "paired": paired}
    pairs = {m: score.pair_summary(scored) for m, scored in paired.items()}
    probes = {m: object_probe(scored) for m, scored in paired.items()}
    families = {r["family"] for r in ordinary["single"]}

    out = ["# Extraction mode comparison", "",
           "**Synthetic items are a smoke test only: they are no evidence of quality on real text.** "
           "Grounding is a substring test; nothing here diagnoses entailment.", "",
           f"- Model: {code(infer.MODEL)}, digest {code(digest[:12])}",
           f"- Items: {len(ordinary['single'])} ordinary in {len(families)} families, "
           f"{len(paired['single'])} paired",
           split_line, *primary(ordinary)]

    out += ["## Paired challenges", "", "A pair is correct only if both views are exact."]
    out += table(["Mode", "Correct before", "Correct after"],
                 [[m, *(ratio(p[s]["correct"], p["pair_count"]) for s in STAGES)]
                  for m, p in pairs.items()])

    matched, excluded = probes["single"]  # eligibility depends only on the input, not the mode
    reasons = "; ".join(f"{reason}: {count}" for reason, count in sorted(excluded.items()))
    out += ["### Exploratory post-hoc diagnostic: changed-property objects", "",
            "Not a primary or strict score. A pair matches if, in both views, the predicted and gold "
            "object sets of the one property with a changed definition are identical strings before "
            "grounding. Subjects and other properties are ignored. A missing or invalid call in "
            "either view fails the pair.", "",
            "Eligible pairs have the same text, property keys and types, exactly one changed "
            "definition, and different nonempty gold object sets for that property.", "",
            f"- Pairs: {pairs['single']['pair_count']} total, {len(matched)} eligible, "
            f"{sum(excluded.values())} excluded" + (f" ({reasons})" if reasons else "")]
    out += table(["Mode", "Object sets match in both views"],
                 [[m, ratio(sum(hits.values()), len(hits))] for m, (hits, _) in probes.items()])

    out += ["## Cost and validity", "",
            "Latency is summed over calls and includes any model load. Calls without a token count "
            "add 0 tokens. Items with an invalid call are incomplete and never exact."]
    body = []
    for name, group in groups.items():
        for mode, scored in group.items():
            if scored:
                s = score.metrics(scored)
                body.append([name, mode, s["calls"]["expected"], s["calls"]["invalid"],
                             f"{s['incomplete_items']}/{len(scored)}", s["prompt_tokens"],
                             s["output_tokens"], f"{s['latency_s']:.1f}",
                             f"{s['latency_s'] / len(scored):.2f}"])
    out += table(["Items", "Mode", "Calls", "Invalid calls", "Incomplete items", "Prompt tokens",
                  "Output tokens", "Latency s", "Latency s/item"], body)
    for mode, scored in rows.items():
        ids = [code(r["id"]) for r in scored if not r["complete"]]
        out.append(f"- Incomplete, {mode}: {', '.join(ids) or 'none'}")

    out += ["", "## Disagreements with gold", "",
            "False positives (FP) and false negatives (FN) as [s, p, o]. Modes that are not listed "
            "for an item have neither.", ""]
    for name, group in groups.items():
        if group["single"]:
            out += [f"### {name.capitalize()}", "", *disagreements(group)]
    return "\n".join(out)


def main():
    if len(sys.argv) != 5:
        sys.exit("usage: python compare.py INPUT.jsonl SINGLE.jsonl REPEATED.jsonl GROUPED.jsonl")
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    print(report(sys.argv[1:]), end="")


if __name__ == "__main__":
    main()
