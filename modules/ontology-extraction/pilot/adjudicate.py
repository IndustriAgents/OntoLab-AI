#!/usr/bin/env python3
"""Turn joined annotations into blind review tasks, then freeze the reviewed answers.

Prepare:  python adjudicate.py prepare JOINED_JSONL REVIEW_FILE
Freeze:   python adjudicate.py freeze JOINED_JSONL COMPLETED_REVIEW_FILE OUTDIR

See ADJUDICATION.md. Inputs are never modified and outputs never overwritten.
"""
import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

from agreement import read_view
from assignments import check_annotation, check_item, filled, read_json, read_jsonl, require

SPLITS = ("explore", "confirm", "diagnostic")
RECORD_FIELDS = {"id", "split", "family", "source", "pair", "text", "schema", "status", "annotations"}
ANNOTATION_FIELDS = {"annotator", "aid", "decisions", "facts", "note"}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def answers(ann, schema):
    """Decision and (s, p, o) triples per property: exactly what scoring depends on."""
    decisions, triples = read_view(ann, schema)
    return {p: (decisions[p], {t for t in triples if t[1] == p}) for p in schema}


def load_joined(path):
    records, ids, pairs = read_jsonl(path), set(), defaultdict(list)
    require(records, f"{path}: no records")
    for r in records:
        name = f"record {r.get('id')!r}"
        require(set(r) == RECORD_FIELDS, f"{name}: missing or unexpected fields")
        check_item(r)
        require(r["id"] not in ids, f"{name}: duplicate id")
        ids.add(r["id"])
        diagnostic = r["split"] == "diagnostic"
        require(r["split"] in SPLITS and filled(r["pair"]) == diagnostic
                and filled(r["source"]) != diagnostic, f"{name}: bad split, pair or source")
        anns = r["annotations"]
        require(isinstance(anns, list) and len(anns) in (1, 2)
                and all(isinstance(a, dict) and set(a) == ANNOTATION_FIELDS for a in anns)
                and [a["annotator"] for a in anns] in (["A"], ["B"], ["A", "B"], ["B", "A"]),
                f"{name}: needs one annotation, or one each from A and B")
        for a in anns:
            errors, _ = check_annotation(r, a)
            require(not errors, f"{name}: {'; '.join(errors)}")
        views = [answers(a, r["schema"]) for a in anns]
        status = "single" if len(views) == 1 else "agree" if views[0] == views[1] else "disagree"
        require(r["status"] == status, f"{name}: status is {r['status']!r} but should be {status!r}")
        if diagnostic:
            pairs[r["pair"]].append(r)
    for name, rows in pairs.items():
        require(len(rows) == 2 and rows[0]["text"] == rows[1]["text"]
                and rows[0]["schema"] != rows[1]["schema"], f"pair {name!r}: needs 2 variants of one text")
    return records


def make_tasks(records, raw):
    """Map item id to blank task. Hashes are keyed by the private joined file, so
    only its holder can link tasks to items; the mapping is recomputed, never stored."""
    def keyed(kind, value):
        return sha(json.dumps([kind, value]).encode() + b"\0" + raw)

    tasks = {}
    for r in records:
        schema = r["schema"]
        # Copy only allowed fields, and hide who wrote which view and in what order.
        views = [{"decisions": {p: a["decisions"][p] for p in schema},
                  "facts": sorted(({k: f[k] for k in "spoe"} for f in a["facts"]),
                                  key=lambda f: (f["p"], f["s"], f["o"]))}
                 for a in sorted(r["annotations"], key=lambda a: keyed("view", a["aid"]))]
        first, last = answers(views[0], schema), answers(views[-1], schema)
        tasks[r["id"]] = {
            "task": keyed("task", r["id"])[:16], "text": r["text"], "schema": schema, "views": views,
            "views_differ_on": [p for p in schema if first[p] != last[p]],
            "final": {"decisions": {p: None for p in schema}, "facts": [], "note": ""},
            "reasons": {p: "" for p in schema}}
    return tasks


def prepare(joined, review_path):
    tasks = make_tasks(load_joined(joined), joined.read_bytes())
    ordered = sorted(tasks.values(), key=lambda t: t["task"])  # hash order is unrelated to item order
    with open(review_path, "x", encoding="utf-8", newline="\n") as out:
        out.write(json.dumps({"tasks": ordered}, ensure_ascii=False, indent=2) + "\n")
    differ = sum(bool(t["views_differ_on"]) for t in ordered)
    print(f"wrote {len(ordered)} tasks to {review_path}; views differ in {differ}")


def check_task(task, got):
    if set(got) != set(task) or any(got[k] != task[k] for k in task if k not in ("final", "reasons")):
        return ["only final and reasons may be edited"], []
    final, reasons, schema = got["final"], got["reasons"], task["schema"]
    if not isinstance(final, dict) or set(final) != {"decisions", "facts", "note"}:
        return ["final needs exactly decisions, facts and note"], []
    if (not isinstance(reasons, dict) or set(reasons) != set(schema)
            or not all(isinstance(v, str) for v in reasons.values())):
        return ["reasons needs one string per property"], []
    errors, warnings = check_annotation(task, final)
    if not errors:
        # If views differ, final must differ from at least one, so this covers every disagreement.
        mine, views = answers(final, schema), [answers(v, schema) for v in task["views"]]
        errors = [f"{p}: final differs from a view, so reasons must say why" for p in schema
                  if any(v[p] != mine[p] for v in views) and not reasons[p].strip()]
    return errors, warnings


def freeze(joined, completed, outdir):
    require(not outdir.exists(), f"{outdir} already exists")
    records, raw = load_joined(joined), joined.read_bytes()
    tasks, review = make_tasks(records, raw), read_json(completed)
    done = review.get("tasks") if isinstance(review, dict) else None
    require(isinstance(done, list) and all(isinstance(t, dict) for t in done), "review needs a tasks list")
    given = {str(t.get("task")): t for t in done}
    require(len(given) == len(done) and set(given) == {t["task"] for t in tasks.values()},
            "tasks are missing, repeated or from a different joined file")
    problems = []
    for task in tasks.values():
        errors, warnings = check_task(task, given[task["task"]])
        problems += [f"{task['task']}: {e}" for e in errors]
        for warning in warnings:
            print(f"warning: {task['task']}: {warning}")
    require(not problems, "review is incomplete or invalid; nothing frozen\n" + "\n".join(problems))

    finals = {i: given[t["task"]]["final"] for i, t in tasks.items()}
    unknown = {i for i, final in finals.items() if "unknown" in final["decisions"].values()}
    lost_pairs = {r["pair"] for r in records if r["id"] in unknown and r["pair"]}
    blobs, manifest = {}, {"joined_sha256": sha(raw), "review_sha256": sha(completed.read_bytes()), "splits": {}}
    for split in SPLITS:
        items = [r for r in records if r["split"] == split]
        if not items:
            continue
        extra = "pair" if split == "diagnostic" else "source"
        rows = [{**{k: r[k] for k in ("id", "family", "split", extra, "text", "schema")},
                 "facts": [{k: f[k] for k in "spoe"} for f in finals[r["id"]]["facts"]]}
                for r in items if r["id"] not in unknown and r["pair"] not in lost_pairs]
        blob = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode("utf-8")
        blobs[f"{split}.jsonl"] = blob
        unresolved = sum(r["id"] in unknown for r in items)
        manifest["splits"][split] = {
            "file": f"{split}.jsonl", "sha256": sha(blob), "items": len(items), "scored": len(rows),
            "unresolved_unknown": unresolved,
            "excluded_with_pair": len(items) - len(rows) - unresolved,
            "scored_empty": sum(not row["facts"] for row in rows),
            "facts": sum(len(row["facts"]) for row in rows),
            "views_differed": sum(r["status"] == "disagree" for r in items)}
    blobs["manifest.json"] = (json.dumps(manifest, indent=2) + "\n").encode()  # last: marks completion
    outdir.mkdir(parents=True)
    for name, blob in blobs.items():
        with open(outdir / name, "xb") as out:
            out.write(blob)
    print(json.dumps(manifest["splits"], indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for command, names in ((prepare, ("joined_jsonl", "review_file")),
                           (freeze, ("joined_jsonl", "completed_review_file", "outdir"))):
        sub = commands.add_parser(command.__name__)
        for name in names:
            sub.add_argument(name, type=Path)
        sub.set_defaults(run=lambda a, c=command, n=names: c(*(getattr(a, x) for x in n)))
    args = parser.parse_args()
    try:
        args.run(args)
    except (ValueError, OSError) as err:
        sys.exit(f"error: {err}")


if __name__ == "__main__":
    main()
