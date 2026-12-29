"""python3 -B folds.py LABELLED.jsonl OUT_DIR [--calibration 5] [--folds 4]

Splits labelled passages by topic ("family"), so checker questions come from extractors that never
saw the topic. The calibration topics are kept out of every fold's training data and are used only
to fit the blend. For each group this writes NAME.train.jsonl (labelled passages to train on; pass
them to make_train.py), NAME.input.jsonl (no facts) and NAME.key.jsonl (reference facts).
"""
import argparse
import random
from pathlib import Path

import rows


def split(labelled, calibration=5, folds=4):
    topics = sorted({row["family"] for row in labelled})
    if calibration < 1 or folds < 2 or len(topics) < calibration + folds:
        raise ValueError("too few topics for this split")
    random.Random(101).shuffle(topics)
    kept, rest = topics[:calibration], topics[calibration:]
    groups = {"calibration": kept, **{f"fold{i}": rest[i::folds] for i in range(folds)}}
    return {name: ([r for r in labelled if r["family"] not in {*held, *kept}],
                   [r for r in labelled if r["family"] in held]) for name, held in groups.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("labelled")
    parser.add_argument("out", type=Path)
    parser.add_argument("--calibration", type=int, default=5)
    parser.add_argument("--folds", type=int, default=4)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for name, (train, held) in split(rows.load(args.labelled), args.calibration, args.folds).items():
        rows.save(args.out / f"{name}.train.jsonl", train)
        rows.save(args.out / f"{name}.key.jsonl", held)
        rows.save(args.out / f"{name}.input.jsonl", [{k: r[k] for k in ("id", "text", "schema")} for r in held])
        print(name, "train", len(train), "held out", len(held))
