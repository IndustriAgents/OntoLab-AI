"""One epoch of answer-token-weighted LoRA training on prepared examples."""
import argparse
import json
from pathlib import Path
import random

from extract import MAX_TOKENS, decode, load_base, nonempty, prompt, read


def target(row):
    """Build the complete property map in mention order, including empty lists."""
    text = row["text"]
    if row.get("scope", "complete") != "complete" or not isinstance(row.get("facts"), list):
        raise ValueError("Provide complete annotations with an explicit facts list")
    groups = {key: [] for key in row["schema"]}
    for fact in row["facts"]:
        p, s, o = (fact[k] for k in ("p", "s", "o"))
        if p not in groups or not all(nonempty(x) and x in text for x in (s, o)):
            raise ValueError("Unknown property or missing source mention")
        if [s, o] in groups[p]:
            raise ValueError("Duplicate training fact")
        groups[p].append([s, o])
    for pairs in groups.values():
        pairs.sort(key=lambda pair: (min(map(text.index, pair)), *map(text.index, pair), pair))
    decode(row, groups)
    return groups


def encode(tokenizer, row):
    x = tokenizer.encode(prompt(tokenizer, row, training=True), add_special_tokens=False)
    answer = json.dumps(target(row), ensure_ascii=False) + "<|im_end|>"
    y = tokenizer.encode(answer, add_special_tokens=False)
    if len(y) > MAX_TOKENS:
        raise ValueError("Answer exceeds the generation budget")
    return x, y


def train(base, rows, out):
    import torch
    from peft import LoraConfig, get_peft_model

    torch.manual_seed(1)
    tokenizer, net = load_base(base)
    data = [encode(tokenizer, row) for row in rows]
    if max(len(x) + len(y) for x, y in data) > net.config.max_position_embeddings:
        raise ValueError("Example exceeds the model context")
    random.Random(1).shuffle(data)
    net.config.use_cache = False
    config = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                        "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(net, config)
    model.peft_config["default"].base_model_name_or_path = "Qwen/Qwen3-8B"
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=1e-4, weight_decay=0)
    steps = (len(data) + 7) // 8
    warm = max(1, steps // 10)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: min((step + 1) / warm, (steps - step) / max(1, steps - warm)))
    scaler = torch.amp.GradScaler("cuda", init_scale=4096)
    model.train()
    torch.manual_seed(1)
    for start in range(0, len(data), 8):
        batch = data[start:start + 8]
        tokens = sum(len(y) for _, y in batch)
        optimizer.zero_grad(set_to_none=True)
        for x, y in batch:
            ids = torch.tensor([x + y], device=model.device)
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(input_ids=ids, logits_to_keep=len(y) + 1).logits[0, :-1]
            loss = torch.nn.functional.cross_entropy(logits.float(), ids[0, -len(y):], reduction="sum")
            scaler.scale(loss / tokens).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(params, 1, error_if_nonfinite=True)
        scaler.step(optimizer)
        scaler.update()
        schedule.step()
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    model.save_pretrained(out, save_embedding_layers=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("input", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a fresh adapter directory")
    import torch
    if not torch.cuda.is_available():
        parser.error("Training requires CUDA")
    train(args.base, read(args.input, training=True), args.out)
