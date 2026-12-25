"""Family-held-out calibration and a single sealed assessment of structured extraction."""

from collections import Counter
import json
from pathlib import Path
import sys

from confidence import probability
from evaluate import evaluate, interval, reliability, spans, close_enough
from exclusions import lines, check, sha
from holdout import DEV
from pair_schema import FRESH
from pair_calibration import ARMS, PRIMARY, select, scores, subset
from pair_output import export, join, keep, validate_output
from prepare import dump


def references(folder, split, rows):
    labeled = []
    for x, g in zip(rows, lines(folder / f"{split}-references.jsonl"), strict=True):
        check(
            all(x[k] == g[k] for k in ("id", "family", "split", "text", "schema")),
            "mismatched references",
        )
        # Unresolved cases remain in inference outputs and are explicitly excluded from scoring.
        if g["facts"] is None:
            continue
        truth = {(f["s"], int(f["p"][1:]), f["o"]) for f in g["facts"]}
        labeled.append(dict(x, truth=truth))
    return labeled


def decisions(rows, arm, cfg, oof):
    values = [
        cfg["oof"][x["id"]] if oof else scores(x, arm, cfg["weights"]) for x in rows
    ]
    return values, cfg["selected"]["cutoff"]


def accepted(rows, values, cutoff):
    results = []
    for x, v in zip(rows, values, strict=True):
        selected = set(keep(x["candidates"], v, cutoff))
        results.append([int(i in selected) for i in range(len(v))])
    return results


def error_type(gold, key):
    s, p, o = key
    if not gold:
        return "empty_reference"
    if (o, p, s) in gold:
        return "reversed"
    if any((s, o) == (a, b) for a, _, b in gold):
        return "wrong_property"
    if any(p == k and close_enough(s, a) and close_enough(o, b) for a, k, b in gold):
        return "boundary"
    if any(s == a and o != b or o == b and s != a for a, _, b in gold):
        return "one_endpoint_matches"
    return "other"


def metrics(rows, flags):
    m = evaluate(rows, flags, 0.5)
    errors = Counter()
    for x, v in zip(rows, flags, strict=True):
        for c, passed in zip(x["candidates"], v, strict=True):
            triple = tuple(c["triple"])
            if passed and triple not in x["truth"]:
                errors[error_type(x["truth"], triple)] += 1
    check(sum(errors.values()) == m["fp"], "inconsistent error counts")
    m.update(errors=errors, fp_per_document=m["fp"] / len(rows))
    return m


def summary(rows, fits, old, oof):
    native = subset(rows, "native_verified")
    simple = [dict(x, candidates=x["records"]) for x in rows]
    m = dict(
        documents=len(rows),
        families=Counter(x["family"] for x in rows),
        facts=sum(len(x["truth"]) for x in rows),
        primary=PRIMARY,
        coverage=dict(
            native=spans(native), expanded=spans(rows), records=spans(simple)
        ),
    )
    for key, source in [("native", native), ("expanded", rows), ("records", simple)]:
        m[key] = metrics(source, [[1] * len(x["candidates"]) for x in source])
    previous = [
        [
            int(probability(c, "gliner", old["weights"]) >= old["cutoff"])
            for c in x["candidates"]
        ]
        for x in native
    ]
    m["previous"] = metrics(native, previous)
    for arm in ARMS:
        source = subset(rows, arm)
        values, cut = decisions(source, arm, fits[arm], oof)
        flags = accepted(source, values, cut)
        m[arm] = metrics(source, flags)
        m[arm]["cutoff"] = cut
        plain = evaluate(source, values, cut)
        m[arm]["removed_overlaps"] = dict(
            tp=plain["tp"] - m[arm]["tp"], fp=plain["fp"] - m[arm]["fp"]
        )
        if oof:
            refit, _ = decisions(source, arm, fits[arm], False)
            m[arm]["refit_in_sample"] = metrics(source, accepted(source, refit, cut))
        m[arm]["reliability"] = reliability(source, values)
        priors = [
            [fits[arm]["folds"][x["family"]]["prior"] if oof else fits[arm]["prior"]]
            * len(x["candidates"])
            for x in source
        ]
        m[arm]["constant"] = reliability(source, priors)
        if arm == PRIMARY:
            m["strict"] = metrics(source, accepted(source, values, max(0.20, cut)))
            m["added_accepted"] = sum(
                f
                for x, vs in zip(source, flags, strict=True)
                for c, f in zip(x["candidates"], vs, strict=True)
                if not c["span_scores"]
            )
            m["added_correct"] = sum(
                f
                for x, vs in zip(source, flags, strict=True)
                for c, f in zip(x["candidates"], vs, strict=True)
                if not c["span_scores"] and tuple(c["triple"]) in x["truth"]
            )
    if not oof:
        m["f1_difference_95"] = {
            key: interval(m[PRIMARY]["families"], m[key]["families"])
            for key in (
                "previous",
                "native_only",
                "native_verified",
                "typed_only",
                "native",
            )
        }
    return m


def signature(folder):
    here = Path(__file__).parent
    method = [
        *here.glob("pair_*.py"),
        here / "typed_spans.py",
        here / "fresh_panel.py",
        here / "pair_run.sh",
        here / "exclusions.py",
        here / "prepare.py",
        here / "pair_topics.json",
        here / "evaluation_schema.py",
        here / "span_model.py",
        here / "spans.py",
        here / "package.py",
        here / "verifier.py",
        here / "evaluate.py",
        here / "confidence.py",
        here / "holdout.py",
        here.parent / "rhf" / "backend.py",
        here.parent / "rhf" / "bridge.cpp",
    ]
    data = [
        folder / f"validation-{name}.jsonl"
        for name in ("candidates", "qwen", "mistral", "records", "spans")
    ]
    return {
        f.name: sha(f)
        for f in method
        + data
        + [
            folder / "data.sha256",
            folder / "models.sha256",
            folder / "previous.json",
            folder / "runtime.sha256",
            folder / "proposals.sha256",
        ]
    }


def run(folder, split):
    check(split in ("validation", "fresh"), "unknown split")
    for line in (folder / "data.sha256").read_text().splitlines():
        digest, name = line.split()
        check(name == Path(name).name and sha(folder / name) == digest, "changed data")
    lock = folder / "pair-freeze.json"
    target = folder / f"{split}-results.json"
    check(not target.exists(), "already scored")
    records = folder / f"{split}-inference.sha256"
    for line in records.read_text().splitlines():
        digest, name = line.split()
        check(
            name == Path(name).name and sha(folder / name) == digest,
            "changed prediction",
        )
    old = json.loads((folder / "previous.json").read_text())["fits"]["gliner"]
    if split == "validation":
        rows = references(folder, split, join(folder, split))
        check(
            Counter(x["family"] for x in rows) == {k: 15 for k in DEV},
            "invalid development split",
        )
        fits = {arm: select(rows, arm) for arm in ARMS}
        with lock.open("x") as out:
            json.dump(
                dict(method=signature(folder), primary=PRIMARY, fits=fits),
                out,
                indent=2,
            )
        lock.chmod(0o400)
    else:
        check(
            sha(lock) == (folder / "pair-freeze.sha256").read_text().split()[0],
            "changed freeze",
        )
        cfg = json.loads(lock.read_text())
        check(
            cfg["method"] == signature(folder) and cfg["primary"] == PRIMARY,
            "method changed",
        )
        fits = cfg["fits"]
        blind = join(folder, split)
        counts = Counter(x["family"] for x in blind)
        check(
            set(counts)
            == {
                "archaeological_sites",
                "transport_access",
                "geodetic_mapping",
                "industrial_robots",
                "industrial_alloys",
                "economics_innovation",
                "air_navigation",
                "wind_climate",
            }
            and set(counts) <= set(FRESH)
            and set(counts.values()) == {12},
            "wrong families",
        )
        values, cut = decisions(blind, PRIMARY, fits[PRIMARY], False)
        outputs = folder / "fresh-structured.jsonl"
        check(not outputs.exists(), "existing predictions")
        dump(outputs, (export(x, v, cut) for x, v in zip(blind, values, strict=True)))
        for x, item, v in zip(blind, lines(outputs), values, strict=True):
            validate_output(x, item, v, cut)
        rows = references(folder, split, blind)
    result = summary(rows, fits, old, split == "validation")
    result["unknown"] = (75 if split == "validation" else 96) - len(rows)
    with target.open("x") as output:
        json.dump(result, output, indent=2)
    for key in ("native", "previous", "records", "expanded", *ARMS, "strict"):
        z = result[key]
        print(key, z["tp"], z["fp"], z["fn"], round(100 * z["f1"], 2))


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2])
