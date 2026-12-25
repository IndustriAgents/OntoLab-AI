"""Evaluation-only local comparison of AutoRE and Qwen on pinned Re-DocRED (see AUTORE.md)."""
import argparse
import json
from pathlib import Path

PID_COUNT = 96
PAIRS = (("adapter", "autore"), ("adapter", "base"), ("base", "autore"))


def need(ok, message):
    if not ok:
        raise ValueError(message)


def read_jsonl(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_rows(path, rows):
    with open(path, "x", encoding="utf-8") as handle:
        handle.writelines(json.dumps(row) + "\n" for row in rows)


def load_verified(rd, test_dir):
    """Return ({id: doc}, properties) after checking both pinned hashes."""
    paths = {key: Path(test_dir) / f"{key}.json" for key in ("test", "properties")}
    for key, path in paths.items():
        need(rd.digest(path) == rd.HASHES[key], f"{path}: sha256 does not match the pinned file")
    docs, properties = rd.load(paths["test"]), rd.load(paths["properties"])
    return {str(i): doc for i, doc in enumerate(docs)}, properties


def check_schema(schema, properties):
    need(isinstance(schema, dict) and len(schema) == PID_COUNT and set(schema) == set(properties),
         f"schema needs exactly the {PID_COUNT} PIDs in properties.json")
    for pid, spec in schema.items():
        need(isinstance(spec, dict) and set(spec) == {"definition", "domain", "range"},
             f"schema {pid}: need exactly definition, domain, range")
        need(isinstance(spec["definition"], str) and spec["definition"].strip(),
             f"schema {pid}: empty definition")


def build_rows(docs, schema):
    """Return gold-free (AutoRE inputs, Qwen inputs, registry reservations)."""
    inputs, qwen, reserved = [], [], []
    for i, doc in docs.items():
        text = " ".join(token for sent in doc["sents"] for token in sent)
        common = {"id": i, "family": "redocred", "split": "sealed", "text": text}
        inputs.append({"id": i, "title": doc["title"], "text": text})
        qwen.append({**common, "schema": schema})
        reserved.append({**common, "source": f"redocred:{i}"})
    return inputs, qwen, reserved


def prepare(rd, test_dir, schema_path, panel):
    docs, properties = load_verified(rd, test_dir)
    schema, panel = rd.load(Path(schema_path)), Path(panel)
    check_schema(schema, properties)
    inputs, qwen, reserved = build_rows(docs, schema)
    panel.mkdir(mode=0o700)  # Refuses to reuse an existing panel.
    write_rows(panel / "manifest.json", [{"sample": list(docs)}])
    write_rows(panel / "inputs.json", [inputs])
    (panel / "properties.json").write_bytes((Path(test_dir) / "properties.json").read_bytes())
    write_rows(panel / "qwen.jsonl", qwen)
    write_rows(panel / "reserved.jsonl", reserved)
    return len(docs)


def check_panel(rd, panel, docs, properties):
    """Rebuild every panel file from the verified originals and require equality."""
    need(rd.digest(panel / "properties.json") == rd.HASHES["properties"], "panel properties.json changed")
    need(rd.load(panel / "manifest.json")["sample"] == list(docs), "manifest is not the full test set")
    actual = read_jsonl(panel / "qwen.jsonl")
    need(actual, "qwen.jsonl is empty")
    check_schema(actual[0].get("schema"), properties)
    inputs, qwen, reserved = build_rows(docs, actual[0]["schema"])
    need(actual == qwen, "qwen.jsonl differs from original docs")
    need(rd.load(panel / "inputs.json") == inputs, "inputs.json differs from original docs")
    need(read_jsonl(panel / "reserved.jsonl") == reserved, "reserved.jsonl differs from original docs")


def check_coverage(name, found, docs):
    missing, extra = [i for i in docs if i not in set(found)], sorted(set(found) - set(docs))
    need(not missing and not extra and len(found) == len(docs),
         f"{name}: need one record per ID; {len(missing)} missing {missing[:5]}, "
         f"{len(extra)} unexpected {extra[:5]}, {len(found) - len(set(found))} duplicate")


def outcome(where, triples, error):
    """Return (triples, error). Declared failures become empty; malformed records raise."""
    if error is not None or triples is None:
        return [], str(error or "unspecified error")
    need(isinstance(triples, list) and all(
        isinstance(t, list) and len(t) == 3 and all(isinstance(x, str) for x in t) for t in triples),
        f"{where}: malformed triples")
    return triples, None


def read_autore(rd, panel, docs):
    folder, outputs = panel / "autore", {}
    check_coverage("autore", [path.stem for path in folder.glob("*.json")], docs)
    for i in docs:
        row = rd.load(folder / f"{i}.json")
        need(isinstance(row, dict) and ("triples" in row or row.get("error") is not None),
             f"autore {i}: record has neither triples nor error")
        outputs[i] = outcome(f"autore {i}", row.get("triples"), row.get("error"))
    return outputs


def read_qwen(path, mode, docs):
    rows, outputs = read_jsonl(path), {}
    for n, row in enumerate(rows, 1):
        need(isinstance(row, dict) and {"id", "call", "mode", "facts", "error"} <= row.keys(),
             f"{mode} record {n}: missing fields")
        need(isinstance(row["id"], str), f"{mode} record {n}: id must be a string")
        need(row["mode"] == mode, f"{mode} record {n}: file contains mode {row['mode']!r}")
        need(row["call"] == 0, f"{mode} record {n}: call must be 0")
    check_coverage(mode, [row["id"] for row in rows], docs)
    for row in rows:
        facts = row["facts"]
        if isinstance(facts, list):
            need(all(isinstance(f, dict) for f in facts), f"{mode} {row['id']}: malformed facts")
            facts = [[f.get("s"), f.get("p"), f.get("o")] for f in facts]
        outputs[row["id"]] = outcome(f"{mode} {row['id']}", facts, row["error"])
    return outputs


def summarize(rd, docs, outputs, properties):
    cases = {}
    for i, doc in docs.items():
        predicted, gold = rd.fact_sets(doc, outputs[i][0], "source")
        cases[i] = [len(predicted & gold), len(predicted), len(gold)]
    counts = [sum(column) for column in zip(*cases.values())]
    return {**rd.prf(counts), "counts": counts, "cases": cases,
            "errors": {i: outputs[i][1] for i in docs if outputs[i][1] is not None},
            "non_pid_predicates": sum(t[1] not in properties for i in docs for t in outputs[i][0])}


def score(rd, test_dir, panel, base, adapter):
    docs, properties = load_verified(rd, test_dir)
    check_panel(rd, Path(panel), docs, properties)
    outputs = {"autore": read_autore(rd, Path(panel), docs), "base": read_qwen(base, "base", docs),
               "adapter": read_qwen(adapter, "adapter", docs)}
    models = {name: summarize(rd, docs, rows, properties) for name, rows in outputs.items()}
    for i in docs:
        need(len({m["cases"][i][2] for m in models.values()}) == 1, f"{i}: gold size differs between models")
    return {"protocol": "separate matched local protocol; not comparable to published figures",
            "documents": len(docs), "models": models,
            "sha256": {"test": rd.HASHES["test"], "properties": rd.HASHES["properties"],
                       "base": rd.digest(Path(base)), "adapter": rd.digest(Path(adapter))},
            "paired_f1": {f"{a},{b}": rd.paired_f1(models[a], models[b], list(docs)) for a, b in PAIRS}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    make, grade = commands.add_parser("prepare"), commands.add_parser("score")
    for name in ("test_dir", "schema", "panel"):
        make.add_argument(name, type=Path)
    for name in ("test_dir", "panel"):
        grade.add_argument(name, type=Path)
    for name in ("--base", "--adapter", "--out"):
        grade.add_argument(name, type=Path, required=True)
    args = parser.parse_args(argv)
    import redocred  # Trusted sibling-repo module, supplied through PYTHONPATH.
    if args.command == "prepare":
        print(f"prepared {prepare(redocred, args.test_dir, args.schema, args.panel)} documents")
        return
    report = score(redocred, args.test_dir, args.panel, args.base, args.adapter)
    write_rows(args.out, [report])
    brief = {name: {k: v for k, v in m.items() if k != "cases"} for name, m in report["models"].items()}
    print(json.dumps({**report, "models": brief}, indent=2))


if __name__ == "__main__":
    main()
