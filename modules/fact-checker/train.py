"""Train the yes/no checker as a LoRA adapter on the 4-bit base model. Needs one CUDA GPU.

python3 -B train.py MODEL PASSAGES OUT --arm value --seed 0
"""
import argparse
import json
from pathlib import Path
import random

import model as base
from groups import build
from questions import check_chat, load

LAYERS = ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']


def encode(tokenizer, group):
    prompts = [base.render(tokenizer, check_chat(case, value)) for case, value, _ in group]
    return tokenizer(prompts, add_special_tokens=False)['input_ids'], [label for *_, label in group]


def fit(model, data, answers, *, epochs=2, rate=1e-4, size=4, max_steps=0, report=print):
    """Train in place. The right answer weighs as much as the wrong ones of its group together."""
    import torch
    order = []
    for _ in range(epochs):
        epoch = list(range(len(data)))
        random.shuffle(epoch)
        order += epoch
    total = -(-len(order) // size)
    warm = max(1, total // 10)
    weights = [p for p in model.parameters() if p.requires_grad]
    device = weights[0].device
    cuda = device.type == 'cuda'
    optimizer = torch.optim.AdamW(weights, lr=rate, weight_decay=0.)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: min((step + 1) / warm, max(0., (total - step) / max(1, total - warm))))
    scaler = torch.amp.GradScaler(device.type, init_scale=2. ** 12, enabled=cuda)
    core = model.get_base_model()
    model.train()
    repeated = 0
    for step in range(min(total, max_steps or total)):
        for _ in range(12):  # An fp16 overflow repeats the batch, so every run makes the same number of updates.
            total_loss = 0.
            for i in order[step * size:(step + 1) * size]:
                ids, labels = data[i]
                longest = max(map(len, ids))
                x = torch.tensor([row + [0] * (longest - len(row)) for row in ids], device=device)
                mask = torch.tensor([[1] * len(row) + [0] * (longest - len(row)) for row in ids], device=device)
                with torch.autocast(device.type, dtype=torch.float16, enabled=cuda):
                    hidden = core.model(input_ids=x, attention_mask=mask, use_cache=False).last_hidden_state
                    last = torch.tensor([len(row) - 1 for row in ids], device=device)
                    logits = core.lm_head(hidden[torch.arange(len(ids), device=device), last])
                # The full vocabulary keeps the reply a plain Yes or No.
                target = torch.tensor([answers[0][0] if label else answers[1][0] for label in labels], device=device)
                weight = torch.tensor([.5 / sum(labels) if label else .5 / (len(labels) - sum(labels))
                                       for label in labels], device=device)
                loss = torch.nn.functional.cross_entropy(logits.float(), target, reduction='none')
                loss = (loss * weight).sum() / size
                scaler.scale(loss).backward()
                total_loss += loss.item()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(weights, 1.)
            before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            if scaler.get_scale() >= before:
                break
            repeated += 1
        else:
            raise FloatingPointError('Overflow did not stop')
        schedule.step()
        report({'step': step + 1, 'of': total, 'loss': round(total_loss, 4), 'repeated': repeated})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('model')
    parser.add_argument('passages')
    parser.add_argument('out', type=Path)
    parser.add_argument('--arm', choices=['value', 'question'], default='value')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--max-steps', type=int, default=0)
    args = parser.parse_args()
    if (args.out / 'adapter_config.json').exists():
        parser.error(f'{args.out} already holds an adapter')
    groups = build(load(args.passages), args.arm)
    if not groups:
        parser.error('No training groups could be built')
    import torch
    from peft import LoraConfig, get_peft_model
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    tokenizer, model = base.start(args.model)
    model.config.use_cache = False
    model.requires_grad_(False)
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=.05, task_type='CAUSAL_LM',
                                             target_modules=LAYERS))
    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / 'log.jsonl', 'w', encoding='utf-8') as log:
        def report(row):
            log.write(json.dumps(row) + '\n')
            log.flush()
            if row['step'] % 20 == 1:
                print(row, flush=True)
        fit(model, [encode(tokenizer, group) for group in groups], base.yes_no(tokenizer),
            max_steps=args.max_steps, report=report)
    model.save_pretrained(args.out)
    print('Saved', args.out)


if __name__ == '__main__':
    main()
