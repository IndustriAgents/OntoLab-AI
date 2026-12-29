"""python3 -B score_yes.py MODEL QUESTIONS OUT.jsonl [--adapter DIR]

Log-odds of "yes" against "no" for each question written by checker.py.
"""
import argparse

import torch

import rows
from generate import batches, load_model

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("model")
parser.add_argument("questions")
parser.add_argument("out")
parser.add_argument("--adapter")
parser.add_argument("--batch", type=int, default=16)
args = parser.parse_args()

tokenizer, model = load_model(args.model, args.adapter)
yes, no = (tokenizer.encode(word, add_special_tokens=False) for word in ("yes", "no"))
if len(yes) != 1 or len(no) != 1:
    raise SystemExit("yes and no must each be one token")
items = rows.load(args.questions)
scores = [None] * len(items)
for group, encoded in batches(tokenizer, items, args.batch):
    with torch.inference_mode():
        logits = model(**encoded, logits_to_keep=1).logits[:, -1].float()
    for i, value in zip(group, (logits[:, yes[0]] - logits[:, no[0]]).tolist()):
        scores[i] = value
rows.save(args.out, ({"key": item["key"], "score": score} for item, score in zip(items, scores)))
print("scored", len(items))
