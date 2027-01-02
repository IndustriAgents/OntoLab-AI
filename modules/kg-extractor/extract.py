"""OntoLab KG Extractor v1.0. One greedy Qwen3-8B generation per passage."""
import argparse
import hashlib
import json
from pathlib import Path

MODEL = "OntoLab KG Extractor v1.0"
WEIGHTS_SHA256 = "8863b8ec4a4d3786b970523465b6a513558806ecc744a6ffec21ae958f9355eb"
DEFAULT_ADAPTER = Path.home() / ".local/share/ontolab/models/kg-extractor"
INSTRUCTION = Path(__file__).with_name("prompt.txt").read_text(encoding="utf-8").rstrip("\n")
MAX_PAIRS = 16
MAX_TOKENS = 2048


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def unique_keys(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return result


def nonempty(value):
    return isinstance(value, str) and bool(value.strip())


def read(path, training=False):
    """Check all records before loading any weights."""
    seen = set()
    rows = []
    with path.open(encoding="utf-8") as file:
        for i, line in enumerate(file, 1):
            if not line.strip():
                continue
            row = json.loads(line, object_pairs_hook=unique_keys)
            if not isinstance(row, dict) or not nonempty(row.get("id")) or row["id"] in seen:
                raise ValueError(f"Missing or duplicate ID at line {i}")
            seen.add(row["id"])
            if not training and set(row) != {"id", "text", "schema"}:
                raise ValueError(f"Expected only id, text and schema at line {i}")
            schema = row.get("schema")
            if not nonempty(row.get("text")) or not isinstance(schema, dict) or not schema:
                raise ValueError(f"Missing text or ontology at line {i}")
            for key, prop in schema.items():
                if not nonempty(key) or not isinstance(prop, dict) or not all(
                    nonempty(prop.get(field)) for field in ("definition", "domain", "range")
                ):
                    raise ValueError(f"Invalid property at line {i}")
            rows.append(row)
    if not rows:
        raise ValueError("Expected at least one passage")
    return rows


def prompt(tokenizer, row, *, training=False):
    # The training corpus includes two field orders. Inference uses the frozen evaluation order.
    fields = ("definition", "domain", "range")
    schema = {key: {k: prop[k] for k in (prop if training else fields) if k in fields}
              for key, prop in row["schema"].items()}
    user = "Schema:\n" + json.dumps(schema, ensure_ascii=False, indent=1) + "\n\nText:\n" + row["text"]
    messages = [{"role": "system", "content": INSTRUCTION}, {"role": "user", "content": user}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                         enable_thinking=False)


def span(text, mention):
    """Return a half-open character span only when the mention is unambiguous."""
    if not mention:
        return None
    start = text.find(mention)
    if start < 0 or text.find(mention, start + 1) >= 0:
        return None
    return [start, start + len(mention)]


def decode(row, answer):
    """Reject the entire reply if a property or pair is malformed."""
    if not isinstance(answer, dict) or answer.keys() != row["schema"].keys():
        raise ValueError("Expected exactly the supplied properties")
    facts = {}
    for key in row["schema"]:
        pairs = answer[key]
        if not isinstance(pairs, list) or len(pairs) > MAX_PAIRS:
            raise ValueError("Invalid pair list")
        for pair in pairs:
            if not isinstance(pair, list) or len(pair) != 2 or not all(map(nonempty, pair)):
                raise ValueError("Expected two nonempty strings")
            subject, obj = pair
            subject.encode("utf-8")
            obj.encode("utf-8")
            facts.setdefault((subject, key, obj), dict(
                s=subject, p=key, o=obj, source_s=subject, source_o=obj,
                span_s=span(row["text"], subject), span_o=span(row["text"], obj)))
    return list(facts.values())


def prediction(row, reply):
    if reply is None:
        return dict(id=row["id"], facts=[], status="error", error="truncated response")
    try:
        facts = decode(row, json.loads(reply, object_pairs_hook=unique_keys))
    except (ValueError, RecursionError):
        return dict(id=row["id"], facts=[], status="error", error="invalid response")
    return dict(id=row["id"], facts=facts, status="ok")


def load_base(base):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(base, padding_side="left", local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        base, local_files_only=True, dtype=torch.float16, attn_implementation="sdpa"
    ).to("cuda" if torch.cuda.is_available() else "cpu")
    if (model.config.model_type, model.config.num_hidden_layers, model.config.hidden_size) != ("qwen3", 36, 4096):
        raise ValueError("Expected the Qwen3-8B base model")
    return tokenizer, model


def model_name(adapter):
    """Distinguish the frozen v1.0 weights from newly trained rank-16 adapters."""
    digest = hashlib.sha256()
    with (adapter / "adapter_model.safetensors").open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() == WEIGHTS_SHA256:
        return MODEL
    return "OntoLab KG Extractor (custom adapter)"


def load_model(base, adapter):
    from peft import PeftModel

    config = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8"))
    if config.get("peft_type") != "LORA" or config.get("r") != 16:
        raise ValueError("Expected the rank-16 OntoLab adapter")
    tokenizer, model = load_base(base)
    tuned = PeftModel.from_pretrained(model, adapter, local_files_only=True)
    return tokenizer, tuned.merge_and_unload().eval()


def generate(tokenizer, model, prompts):
    import torch

    inputs = tokenizer(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to(model.device)
    end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=MAX_TOKENS, do_sample=False, num_beams=1,
                                temperature=None, top_k=None, top_p=None,
                                eos_token_id=end, pad_token_id=tokenizer.pad_token_id)
    for tokens in output[:, inputs.input_ids.shape[1]:].tolist():
        yield tokenizer.decode(tokens[:tokens.index(end)], skip_special_tokens=True) if end in tokens else None


def extract(rows, tokenizer, respond, out, batch_size):
    """Batch by prompt length, then restore input order for scoring."""
    if batch_size < 1:
        raise ValueError("Batch size must be positive")
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    with (out / "input.jsonl").open("x", encoding="utf-8") as file:
        for row in rows:
            print(compact(row), file=file)
    prompts = [prompt(tokenizer, row) for row in rows]
    order = sorted(range(len(rows)), key=lambda i: len(prompts[i]))
    results = [None] * len(rows)
    for start in range(0, len(rows), batch_size):
        batch = order[start:start + batch_size]
        replies = list(respond([prompts[i] for i in batch]))
        if len(replies) != len(batch):
            raise ValueError("Expected one response per passage")
        for i, reply in zip(batch, replies):
            results[i] = prediction(rows[i], reply)
    pending = out / "facts.partial"
    with pending.open("x", encoding="utf-8") as file:
        for result in results:
            print(compact(result), file=file)
    pending.rename(out / "facts.jsonl")
    return sum(result["status"] == "error" for result in results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", action="version", version=MODEL)
    parser.add_argument("base", type=Path, help="Local Qwen3-8B directory")
    parser.add_argument("input", type=Path, help="UTF-8 JSONL passages")
    parser.add_argument("out", type=Path, help="New run directory")
    parser.add_argument("--adapter", type=Path, default=DEFAULT_ADAPTER)
    parser.add_argument("--batch", type=int, default=8)
    args = parser.parse_args()
    if args.batch < 1 or args.out.exists():
        parser.error("Choose a positive batch size and a fresh output directory")
    if not args.base.is_dir() or not (args.adapter / "adapter_model.safetensors").is_file():
        parser.error("Provide the local Qwen3-8B base and the trained rank-16 adapter")
    name = model_name(args.adapter)
    if args.adapter == DEFAULT_ADAPTER and name != MODEL:
        parser.error("The installed adapter does not match v1.0. Use --adapter for a custom checkpoint.")
    rows = read(args.input)
    tokenizer, model = load_model(args.base, args.adapter)
    failed = extract(rows, tokenizer, lambda batch: generate(tokenizer, model, batch), args.out, args.batch)
    print(f"{name} · {len(rows)} passages · {failed} invalid responses")


if __name__ == "__main__":
    main()
