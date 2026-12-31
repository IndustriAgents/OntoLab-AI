"""python3 -B sample.py MODEL INPUT OUT.jsonl --adapter DIR [--n 8]

The plain answer plus n sampled answers per passage (temperature 0.7, top-p 0.95).
"""
import argparse

import torch

import rows
from generate import batches, generate, load_model, read

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("model")
parser.add_argument("input")
parser.add_argument("out")
parser.add_argument("--adapter", required=True)
parser.add_argument("--n", type=int, default=8)
parser.add_argument("--batch", type=int, default=4)
args = parser.parse_args()

tokenizer, model = load_model(args.model, args.adapter)
items = rows.load(args.input)
done = [None] * len(items)
torch.manual_seed(0)
for group, encoded in batches(tokenizer, items, args.batch):
    plain = generate(tokenizer, model, encoded, 1024)
    sampled = generate(tokenizer, model, encoded, 1024, do_sample=True, temperature=.7, top_p=.95,
                       num_return_sequences=args.n)
    for k, i in enumerate(group):
        done[i] = {"id": items[i]["id"], "greedy": read(tokenizer, plain[k], items[i]),
                   "samples": [read(tokenizer, ids, items[i]) for ids in sampled[k * args.n:(k + 1) * args.n]]}
rows.save(args.out, done)
print("passages", len(done), "invalid answers", sum(s["error"] is not None for r in done for s in [r["greedy"], *r["samples"]]))
