"""Model loading and generation shared by predict.py, sample.py and score_yes.py. Needs a GPU."""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import rows

END = "<|im_end|>"


def load_model(path, adapter=None):
    tokenizer = AutoTokenizer.from_pretrained(path, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float16, attn_implementation="sdpa").to("cuda")
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    return tokenizer, model.eval()


def batches(tokenizer, items, size):
    """Yields (positions, encoded prompts), shortest prompts first."""
    prompts = [rows.prompt(tokenizer, item) for item in items]
    order = sorted(range(len(items)), key=lambda i: len(prompts[i]))
    for start in range(0, len(order), size):
        group = order[start:start + size]
        yield group, tokenizer([prompts[i] for i in group], return_tensors="pt", padding=True,
                               add_special_tokens=False).to("cuda")


def generate(tokenizer, model, encoded, max_new_tokens, **sampling):
    options = sampling or {"do_sample": False, "temperature": None, "top_p": None}
    with torch.inference_mode():
        out = model.generate(**encoded, max_new_tokens=max_new_tokens, top_k=None, **options,
                             eos_token_id=tokenizer.convert_tokens_to_ids(END),
                             pad_token_id=tokenizer.pad_token_id)
    return out[:, encoded["input_ids"].shape[1]:].tolist()


def read(tokenizer, ids, item):
    """A cut-off or invalid reply counts as an empty answer and keeps its error."""
    end = tokenizer.convert_tokens_to_ids(END)
    finished = end in ids
    raw = tokenizer.decode(ids[:ids.index(end)] if finished else ids, skip_special_tokens=True)
    try:
        if not finished:
            raise ValueError("reply cut off")
        return {"facts": rows.parse(raw, item), "raw": raw, "error": None}
    except ValueError as exc:
        return {"facts": [], "raw": raw, "error": str(exc)}
