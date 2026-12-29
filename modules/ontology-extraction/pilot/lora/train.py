"""python3 -B train.py MODEL DATA OUT --seed 0 [--epochs 1] [--max-steps N]

LoRA training in half precision for the extractor (one epoch) or the checker (two epochs).
The row type decides the prompt; see rows.py. Needs a GPU with 32 GB. Saves an adapter per epoch
and cannot resume.
"""
import argparse
import json
import random
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

import rows

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("model")
parser.add_argument("data")
parser.add_argument("out", type=Path)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--epochs", type=int, default=1)
parser.add_argument("--batch", type=int, default=8)
parser.add_argument("--lr", type=float, default=1e-4)
parser.add_argument("--max-steps", type=int, default=0)
args = parser.parse_args()

random.seed(args.seed)
torch.manual_seed(args.seed)
tokenizer = AutoTokenizer.from_pretrained(args.model)
examples = [(tokenizer(rows.prompt(tokenizer, item), add_special_tokens=False)["input_ids"],
             tokenizer(rows.answer(item) + "<|im_end|>", add_special_tokens=False)["input_ids"])
            for item in rows.load(args.data)]
print("examples", len(examples), "longest", max(len(p) + len(y) for p, y in examples), flush=True)

model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float16, attn_implementation="sdpa").to("cuda")
model.config.use_cache = False
model = get_peft_model(model, LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
params = [p for p in model.parameters() if p.requires_grad]
assert all(p.dtype == torch.float32 for p in params)
optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
total = -(-len(examples) // args.batch) * args.epochs
warm = max(1, total // 10)
schedule = torch.optim.lr_scheduler.LambdaLR(
    optimizer, lambda s: min((s + 1) / warm, max(0.0, (total - s) / max(1, total - warm))))
scaler = torch.amp.GradScaler("cuda", init_scale=2.0 ** 12)


def answer_logits(prompt, reply):
    ids = torch.tensor([prompt + reply], device="cuda")
    with torch.autocast("cuda", dtype=torch.float16):
        return ids, model(input_ids=ids, logits_to_keep=len(reply) + 1).logits


model.train()
# Fail now, not mid-run, if the longest example does not fit.
answer_logits(*max(examples, key=lambda e: len(e[0]) + len(e[1])))[1].float().mean().backward()
print("longest example fits, peak GB", round(torch.cuda.max_memory_allocated() / 2**30, 1), flush=True)
optimizer.zero_grad(set_to_none=True)
torch.manual_seed(args.seed)

args.out.mkdir(parents=True, exist_ok=True)
step, skipped, started = 0, 0, time.time()
with open(args.out / "train.log.jsonl", "w") as log:
    for epoch in range(args.epochs):
        order = list(range(len(examples)))
        random.shuffle(order)
        for start in range(0, len(order), args.batch):
            group = [examples[i] for i in order[start:start + args.batch]]
            tokens, loss_sum = sum(len(y) for _, y in group), 0.0
            for prompt, reply in group:
                ids, logits = answer_logits(prompt, reply)
                loss = torch.nn.functional.cross_entropy(
                    logits[0, :-1].float(), ids[0, -len(reply):], reduction="sum") / tokens
                scaler.scale(loss).backward()
                loss_sum += loss.item()
            scaler.unscale_(optimizer)
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
            before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            skipped += scaler.get_scale() < before
            optimizer.zero_grad(set_to_none=True)
            schedule.step()
            step += 1
            record = {"step": step, "epoch": epoch + 1, "loss": round(loss_sum, 4), "norm": round(norm, 3),
                      "skipped": skipped, "seconds": round(time.time() - started, 1)}
            log.write(json.dumps(record) + "\n")
            log.flush()
            print(record, flush=True)
            if step == args.max_steps:
                break
        model.save_pretrained(args.out / f"epoch{epoch + 1}")
        if step == args.max_steps:
            break
print("done", flush=True)
