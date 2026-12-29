"""python3 -B predict.py MODEL INPUT OUT.jsonl [--adapter DIR]   One plain answer per passage."""
import argparse

import rows
from generate import batches, generate, load_model, read

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("model")
parser.add_argument("input")
parser.add_argument("out")
parser.add_argument("--adapter")
parser.add_argument("--batch", type=int, default=8)
args = parser.parse_args()

tokenizer, model = load_model(args.model, args.adapter)
items = rows.load(args.input)
done = [None] * len(items)
for group, encoded in batches(tokenizer, items, args.batch):
    for i, ids in zip(group, generate(tokenizer, model, encoded, 2048)):
        done[i] = {"id": items[i]["id"], **read(tokenizer, ids, items[i])}
rows.save(args.out, done)
print("passages", len(done), "invalid", sum(r["error"] is not None for r in done))
