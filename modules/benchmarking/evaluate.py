"""Score directed triples against one frozen reference. Python standard library only."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import random
import re
from statistics import mean

from build import load_catalog, render

PROTOCOL = "ontolab-exact-v1"
DRAWS = 2000


def unique_keys(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result


def parse(text):
    return json.loads(text, object_pairs_hook=unique_keys)


def index(rows):
    by_id = {}
    for row in rows:
        key = row["id"]
        if not isinstance(key, str) or not key.strip() or key in by_id:
            raise ValueError("Each row needs a unique nonempty string ID")
        by_id[key] = row
    if not by_id:
        raise ValueError("Empty file")
    return by_id


def load(path):
    return index(parse(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip())


def triples(row):
    facts = row["facts"]
    if not isinstance(facts, list):
        raise ValueError("Expected a facts list")
    result = set()
    for fact in facts:
        parts = tuple(fact[k] for k in ("s", "p", "o"))
        if not all(isinstance(s, str) and s.strip() for s in parts):
            raise ValueError("Triple fields must be nonempty strings")
        result.add(parts)
    return result


def fingerprint(value):
    canonical = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode()).hexdigest()


def reference(rows):
    gold = {}
    for key, row in rows.items():
        family = row["family"]
        if not isinstance(family, str) or not family.strip():
            raise ValueError("Missing family")
        gold[key] = (family, triples(row))
        if "schema" in row and any(p not in row["schema"] for _, p, _ in gold[key][1]):
            raise ValueError("Gold property absent from schema")
    if not any(facts for family, facts in gold.values()):
        raise ValueError("A ranked dataset needs positive reference facts")
    return gold


def ratio(a, b):
    return a / b if b else 0.0


def f1(tp, fp, fn):
    return ratio(2 * tp, 2 * tp + fp + fn)


def score(gold, answers):
    if answers.keys() != gold.keys():
        raise ValueError(f"Case mismatch: {len(gold.keys()-answers.keys())} missing, "
                         f"{len(answers.keys()-gold.keys())} extra")
    counts = defaultdict(Counter)
    for key, (family, target) in gold.items():
        row = answers[key]
        status = row.get("status", "ok")
        if status not in ("ok", "error", "timeout", "abstain"):
            raise ValueError("Unknown prediction status")
        failed = status in ("error", "timeout") or row.get("error") is not None
        found = triples(row)
        if found and (failed or status == "abstain"):
            raise ValueError("Nonempty prediction marked failed or abstained")
        counts[family].update(tp=len(target & found), fp=len(found-target), fn=len(target-found),
                              duplicates=len(row["facts"])-len(found), failures=int(failed),
                              negatives=int(not target), correct_empty=int(not target and not found and not failed),
                              answered=int(bool(found)), cases=1,
                              exact_cases=int(not failed and target == found),
                              false_positives_empty=int(not target and bool(found)),
                              empty_errors=int(not target and failed),
                              multi_cases=int(len(target) >= 2),
                              multi_hits=len(target & found) if len(target) >= 2 else 0,
                              multi_gold=len(target) if len(target) >= 2 else 0)
    total = sum(counts.values(), Counter())
    tp, fp, fn = (total[k] for k in ("tp", "fp", "fn"))
    family_scores = {key: f1(c["tp"], c["fp"], c["fn"]) for key, c in sorted(counts.items())
                     if c["tp"] + c["fn"]}
    metrics = {k: total[k] for k in ("tp", "fp", "fn", "duplicates", "failures", "answered",
                                     "cases", "negatives", "correct_empty", "false_positives_empty",
                                     "empty_errors", "exact_cases", "multi_cases", "multi_hits", "multi_gold")}
    metrics.update(precision=ratio(tp, tp+fp), recall=ratio(tp, tp+fn), micro=f1(tp, fp, fn),
                   macro=mean(family_scores.values()),
                   exact_rate=total["exact_cases"]/total["cases"],
                   invalid_rate=total["failures"]/total["cases"],
                   empty_accuracy=total["correct_empty"]/total["negatives"] if total["negatives"] else None,
                   empty_fp_rate=total["false_positives_empty"]/total["negatives"] if total["negatives"] else None,
                   multi_recall=total["multi_hits"]/total["multi_gold"] if total["multi_gold"] else None)
    return metrics, family_scores


def interval(values):
    """Resample whole families. For deltas, values are paired differences."""
    if len(values) < 2:
        return None
    rng = random.Random(0)
    draws = sorted(sum(rng.choices(values, k=len(values))) / len(values) for _ in range(DRAWS))
    return [draws[DRAWS//40], draws[-1-DRAWS//40]]


def label(value):
    if not isinstance(value, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9 ._+()-]{0,63}", value):
        raise ValueError("Use a short public label without paths, URLs or contact details")
    return value


def evaluate(spec, folder):
    refs = load(folder / spec["reference"])
    gold = reference(refs)
    digest = fingerprint(refs)
    if "reference_sha256" in spec and spec["reference_sha256"] != digest:
        raise ValueError("Reference has changed since the plan was created")
    results, seen = [], set()
    if not spec["runs"]:
        raise ValueError("No runs supplied")
    for run in spec["runs"]:
        model, method = label(run["model"]), label(run["method"])
        access = run["access"]
        if access not in ("guided", "open", "mapped"):
            raise ValueError("Expected guided, open or mapped schema access")
        identity = (model, method, access)
        if identity in seen:
            raise ValueError("Duplicate system in run plan")
        seen.add(identity)
        predictions = load(folder / run["predictions"])
        if "predictions_sha256" in run and run["predictions_sha256"] != fingerprint(predictions):
            raise ValueError("Predictions have changed since the plan was created")
        metrics, families = score(gold, predictions)
        if not results:
            baseline = families
        delta = [v - baseline[k] for k, v in families.items()]
        results.append(dict(model=model, method=method, access=access, **metrics,
                            predictions_sha256=fingerprint(predictions),
                            ci=interval(list(families.values())), delta=mean(delta),
                            delta_ci=interval(delta)))
    return dict(protocol=PROTOCOL, dataset=label(spec["dataset"]), split=label(spec["split"]),
                reference_sha256=digest, families=len(baseline),
                total_families=len({f for f, _ in gold.values()}), cases=len(gold),
                runs=results)


def percent(x):
    return round(100*x, 2)


def bounds(pair):
    return " – ".join(str(percent(v)) for v in pair) if pair else "n/a"


def board(report, demo):
    rows = []
    baseline = report["runs"][0]
    for run in report["runs"]:
        rows.append(dict(model=run["model"], method=run["method"]+" · "+run["access"],
                         score=percent(run["macro"]), **{
                             "Micro F1": percent(run["micro"]), "Precision": percent(run["precision"]),
                             "Recall": percent(run["recall"]), "Δ pp": percent(run["delta"]),
                             "Δ 95% CI": bounds(run["delta_ci"]), "Errors": run["failures"]}))
    scope = "Demo" if demo else "Evaluated"
    has_errors = any(r["failures"] for r in report["runs"])
    if has_errors:
        scope = "Diagnostic"
    return dict(id="local-evaluation", scope=scope, title=report["dataset"]+" · "+report["split"],
                metric="Macro F1", source=PROTOCOL, rows=rows, evaluation=True, unranked=has_errors,
                context=f"{report['cases']} cases · {report['families']} positive families of "
                        f"{report['total_families']} · Exact directed triples. "
                        "Precision and recall pool all facts. Macro F1 weights positive families equally.",
                action=("Fictional predictions for testing only. " if demo else "") +
                       ("Errors detected. Ranking disabled. " if has_errors else "") +
                       f"Δ compares against {baseline['model']} · {baseline['method']} · {baseline['access']}. "
                       "Intervals resample families. Open outputs are scored against target labels.")


def export(report, out):
    catalog = load_catalog()
    catalog["boards"].insert(0, board(report, report["demo"]))
    html = render(catalog)
    out.mkdir(parents=True, exist_ok=False)
    (out / "leaderboard.html").write_text(html, encoding="utf-8")
    (out / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    with (out / "scores.csv").open("w", newline="", encoding="utf-8") as file:
        meta = {k: v for k, v in report.items() if k != "runs"}
        writer = csv.DictWriter(file, fieldnames=list(meta | report["runs"][0]))
        writer.writeheader()
        for row in report["runs"]:
            writer.writerow({**meta, **row})


def prepare(path, out):
    """Export model inputs without family names, annotations or extra metadata."""
    rows = load(path)
    reference(rows)
    inputs = []
    for key, row in rows.items():
        if not isinstance(row["text"], str) or not isinstance(row["schema"], dict):
            raise ValueError("Expected text and schema for each case")
        schema = {}
        for prop, spec in row["schema"].items():
            schema[prop] = {}
            for field in ("domain", "range", "definition"):
                if not isinstance(spec[field], str):
                    raise ValueError("Invalid schema description")
                schema[prop][field] = spec[field]
        inputs.append(dict(id=key, text=row["text"], schema=schema))
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    for name in ("guided", "open"):
        with (out / (name+".jsonl")).open("w", encoding="utf-8") as file:
            for row in inputs:
                if name == "open":
                    row = {"id": row["id"], "text": row["text"]}
                file.write(json.dumps(row)+"\n")
    print("Reference SHA-256", fingerprint(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--plan", type=Path)
    source.add_argument("--prepare", type=Path, help="Create guided and open inputs from a reference")
    source.add_argument("--demo", action="store_true", help="Run the fictional self-test")
    parser.add_argument("out", type=Path, help="Fresh report directory")
    args = parser.parse_args()
    try:
        if args.prepare:
            prepare(args.prepare, args.out)
            return
        if args.demo:
            from demo import demo
            report = demo()
        else:
            report = evaluate(parse(args.plan.read_text(encoding="utf-8")), args.plan.parent)
        report["demo"] = args.demo
        export(report, args.out)
        count = len(report["runs"])
        print(f"Scored {count} system{'s' if count != 1 else ''} on {report['cases']} cases.")
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
