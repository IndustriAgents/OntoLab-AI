#!/usr/bin/env python3
"""Build the registry of pilot items that must never be used for training.

Usage: python reserve.py NATURAL_JSONL OUTPUT

Reads NATURAL_JSONL (60 rows) plus pairs.jsonl and machine.jsonl (20 rows each)
from the folder containing this script. OUTPUT is a new JSONL file in the format
of finetune.load_registry; an existing file is never overwritten.

THE REGISTRY IS PARTIAL. It covers only these 100 pilot rows. Add every held-out
and benchmark item before any training. Nothing here uses the network.
"""
import argparse
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

from assignments import check_item, filled, load_natural, load_pairs, read_jsonl, require
from finetune import fold, key, load_registry, require_new

MACHINE_FILE = Path(__file__).parent / "machine.jsonl"


def read_natural(path):
    # load_natural silently drops machine rows, so check the whole file first.
    everything = read_jsonl(path)
    require(len(everything) == 60, f"{path}: need 60 rows, got {len(everything)}")
    for row in everything:
        require("pair" not in row, f"natural item {row.get('id')!r}: must not have a pair field")
        require(row.get("split") != "machine", f"natural item {row.get('id')!r}: split is machine")
    families = load_natural(path)
    names = Counter(key(name) for groups in families.values() for name in groups)
    repeated = sorted(name for name, n in names.items() if n > 1)
    require(not repeated, f"the 20 natural families must be disjoint; repeated: {repeated}")
    return [row for groups in families.values() for group in groups.values() for row in group]


def read_machine():
    rows = read_jsonl(MACHINE_FILE)
    require(len(rows) == 20, f"machine.jsonl: need 20 rows, got {len(rows)}")
    for row in rows:
        check_item(row)
        name = f"machine item {row['id']!r}"
        require(row["split"] == "machine", f"{name}: unexpected split {row['split']!r}")
        require("source" not in row, f"{name}: fictional rows must not have a source")
        require("pair" not in row or filled(row["pair"]),
                f"{name}: pair must be a non-empty string or absent")
    sizes = Counter(row["pair"] for row in rows if "pair" in row)
    require(sorted(sizes.values()) == [2] * 4,
            f"machine.jsonl: need 4 pairs of 2 rows, got {dict(sizes)}")
    return rows


def source_of(row):
    if "source" in row:  # natural: bare lowercase DOI, because finetune compares sources as strings
        return re.sub(r"^(https?://(dx\.)?doi\.org/|doi:\s*)", "", row["source"].strip().lower())
    kind, name = ("pair", row["pair"]) if "pair" in row else ("item", row["id"])
    return f"synthetic:{row['split']}:{kind}:{name}"


def check_unique(rows):
    ids, texts = {}, {}
    for row in rows:
        first = ids.setdefault(key(row["id"]), row)
        require(first is row, f"id {row['id']!r} ({row['split']}) collides with "
                              f"{first['id']!r} ({first['split']})")
        first = texts.setdefault(fold(row["text"]), row)
        same_pair = ("pair" in row and row["pair"] == first.get("pair")
                     and row["split"] == first["split"])
        require(first is row or same_pair,
                f"items {first['id']!r} and {row['id']!r} share a text but are not one pair")


def build(natural_path):
    natural = read_natural(natural_path)
    fictional = [row for pair in load_pairs().values() for row in pair] + read_machine()
    rows = natural + fictional
    require(len(rows) == 100, f"need 100 rows, got {len(rows)}")
    check_unique(rows)
    shared = {key(r["family"]) for r in natural} & {key(r["family"]) for r in fictional}
    if shared:
        print(f"warning: families in both natural and fictional rows: {sorted(shared)}",
              file=sys.stderr)
    # id, family, split and text stay verbatim: finetune.load_heldout compares them exactly.
    return [{"id": r["id"], "family": r["family"], "split": r["split"],
             "source": source_of(r), "text": r["text"]} for r in rows]


def write_registry(rows, output):
    with open(output, "x", encoding="utf-8") as out:  # never overwrites
        try:
            out.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
            out.flush()
            loaded, _ = load_registry(output)
            require(loaded == rows, "registry did not read back unchanged")
        except BaseException:
            out.close()
            output.unlink()  # created above, so this cannot remove an older file
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("natural", type=Path, metavar="NATURAL_JSONL")
    parser.add_argument("output", type=Path, metavar="OUTPUT")
    args = parser.parse_args()
    os.umask(0o077)  # the registry holds full texts; readable by the owner only
    try:
        require_new(args.output)
        rows = build(args.natural)
        write_registry(rows, args.output)
    except (ValueError, OSError) as err:
        sys.exit(f"error: {err}")
    counts = Counter(row["split"] for row in rows)
    print(f"wrote {len(rows)} reserved rows to {args.output}: "
          + ", ".join(f"{n} {split}" for split, n in counts.items()))
    print("PARTIAL REGISTRY: add all held-out and benchmark items before any training.")


if __name__ == "__main__":
    main()
