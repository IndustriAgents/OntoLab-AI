"""Small QLoRA pilot for Qwen3-8B: preflight, train, predict. See TRAINING.md.

preflight uses only the standard library. ML packages, infer.py and score.py are
imported only by train and predict.
"""
import argparse
import hashlib
import json
import math
import os
import random
import re
import sys
import time
import unicodedata
from collections import Counter
from datetime import date
from importlib.metadata import version
from pathlib import Path

MODEL = "Qwen/Qwen3-8B"
PACKAGES = ("torch", "transformers", "peft", "accelerate", "bitsandbytes")
SPLITS = {"explore", "confirm", "diagnostic", "machine", "sealed", "train"}
LITERALS = {"integer", "decimal", "date", "string"}
ITEM_KEYS = {"id", "family", "split", "text", "schema"}
EVAL_METADATA = {"pair", "source"}
REGISTRY_KEYS = {"id", "family", "split", "source", "text"}
REVIEW_TEXT = ("source", "rights", "annotator", "reviewer")
REVIEW_TRUE = ("human_reviewed", "complete", "approved")
HYGIENE_TRUE = ("no_benchmark_derived_rows", "no_heldout_derived_rows")
NEAR_DUPLICATE = 0.6  # shared 5-grams / smaller text's 5-grams; uncalibrated


# ---------- reading ----------

def unique_keys(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON key")
    return obj


def read_json(path):
    raw = Path(path).read_bytes()
    try:
        value = json.loads(raw.decode("utf-8"), object_pairs_hook=unique_keys)
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from None
    return value, hashlib.sha256(raw).hexdigest()


def read_jsonl(path):
    raw = Path(path).read_bytes()
    rows = []
    # Not splitlines(): it would also split on U+2028 inside JSON strings.
    for number, line in enumerate(raw.decode("utf-8").split("\n"), 1):
        if line.strip():
            try:
                rows.append(json.loads(line, object_pairs_hook=unique_keys))
            except ValueError as error:
                raise ValueError(f"{path}:{number}: {error}") from None
    return rows, hashlib.sha256(raw).hexdigest()


# ---------- validation ----------

def fail(errors):
    if errors:
        raise ValueError("\n".join(errors))


def is_text(value):
    return isinstance(value, str) and bool(value.strip())


def key(value):
    """Normalize an identifier for comparison."""
    return unicodedata.normalize("NFKC", value).strip().casefold()


def fold(text):
    """Normalize prose: compatibility forms, case, punctuation, whitespace."""
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold()))


def grams(text):
    text = re.sub(r"\d+", "0", fold(text))  # number swaps still match
    return {text[i:i + 5] for i in range(max(1, len(text) - 4))}


def near_duplicate(a, b):
    return len(a & b) / min(len(a), len(b)) >= NEAR_DUPLICATE


def past_date(value):
    try:
        return date.fromisoformat(value) <= date.today()
    except (TypeError, ValueError):
        return False


def duplicate_ids(rows, label):
    counts = Counter(row["id"] for row in rows)
    return [f"{label}: duplicate id {i!r}" for i, n in counts.items() if n > 1]


def fact_error(fact, item):
    if not isinstance(fact, dict) or set(fact) != {"s", "p", "o", "e"}:
        return "needs exactly the keys s, p, o, e"
    if not all(is_text(value) for value in fact.values()):
        return "values must be non-empty strings"
    if any(fact[k] != fact[k].strip() for k in "so"):
        return "s and o must not have surrounding whitespace"
    if fact["p"] not in item["schema"]:
        return "p is not a schema key"
    if fact["e"] not in item["text"]:
        return "e is not a contiguous quote from text"
    if fact["s"] not in fact["e"] or fact["o"] not in fact["e"]:
        return "s and o must both appear exactly inside e"
    if item["schema"][fact["p"]]["range"] in LITERALS - {"string"}:
        before = r"(?<!\d)(?<!\d[.,])" if fact["o"][0].isdigit() else ""
        after = r"(?![.,]?\d)" if fact["o"][-1].isdigit() else ""
        if not re.search(before + re.escape(fact["o"]) + after, fact["e"]):
            return "o cuts a longer number in e"
    return None


def gold_errors(facts, item):
    errors, seen = [], set()
    for number, fact in enumerate(facts, 1):
        error = fact_error(fact, item)
        if not error and (fact["s"], fact["p"], fact["o"]) in seen:
            error = "duplicate s, p, o"
        if error:
            errors.append(f"fact {number}: {error}")
        else:
            seen.add((fact["s"], fact["p"], fact["o"]))
    return errors


def item_errors(item, training):
    allowed = ITEM_KEYS | {"facts"} | (set() if training else EVAL_METADATA)
    if not isinstance(item, dict) or not ITEM_KEYS <= set(item) <= allowed:
        return ["missing or unexpected item keys"]
    if not all(is_text(item[k]) for k in ("id", "family", "split", "text")):
        return ["id, family, split and text must be non-empty strings"]
    errors = [f"{k} must be a non-empty string or null" for k in sorted(EVAL_METADATA)
              if item.get(k) is not None and not is_text(item[k])]
    if item["split"] not in SPLITS or (item["split"] == "train") != training:
        errors.append("split must be 'train'" if training else "split must be a non-train split")
    if not fold(item["text"]):
        errors.append("text has no words")
    if not isinstance(item["schema"], dict) or not item["schema"]:
        return errors + ["schema must be a non-empty object"]
    for name, spec in item["schema"].items():
        if (not is_text(name) or not isinstance(spec, dict)
                or set(spec) != {"definition", "domain", "range"}
                or not all(is_text(value) for value in spec.values())):
            return errors + ["schema entries need exactly definition, domain, range strings"]
        if key(spec["domain"]) in LITERALS:
            errors.append(f"schema {name!r}: domain cannot be a literal")
        if key(spec["range"]) in LITERALS and spec["range"] not in LITERALS:
            errors.append(f"schema {name!r}: write literal ranges in lowercase")
    if training:
        if not isinstance(item.get("facts"), list):
            errors.append("facts must be an explicit list ([] if reviewed as having none)")
        else:
            errors += gold_errors(item["facts"], item)
    return errors


def manifest_errors(manifest, rows, train_sha):
    if not isinstance(manifest, dict) or set(manifest) != {
            "train_sha256", "benchmark_hygiene", "reviews"}:
        return ["manifest needs exactly train_sha256, benchmark_hygiene, reviews"]
    errors = []
    if manifest["train_sha256"] != train_sha:
        errors.append(f"manifest: train_sha256 does not match the training file ({train_sha})")

    hygiene = manifest["benchmark_hygiene"]
    if not isinstance(hygiene, dict):
        hygiene = {}
    errors += [f"benchmark_hygiene: {k} must be true"
               for k in HYGIENE_TRUE if hygiene.get(k) is not True]
    errors += [f"benchmark_hygiene: {k} is required"
               for k in ("declared_by", "method") if not is_text(hygiene.get(k))]
    if not past_date(hygiene.get("declared_on")):
        errors.append("benchmark_hygiene: declared_on must be a non-future YYYY-MM-DD date")

    reviews = manifest["reviews"]
    if not isinstance(reviews, dict):
        return errors + ["manifest: reviews must be an object keyed by row id"]
    ids = {row["id"] for row in rows}
    errors += [f"review {i!r}: no such training row" for i in sorted(set(reviews) - ids)]
    for i in sorted(ids):
        review = reviews.get(i)
        if not isinstance(review, dict):
            errors.append(f"row {i!r}: no review")
            continue
        errors += [f"review {i!r}: {k} is required"
                   for k in REVIEW_TEXT if not is_text(review.get(k))]
        errors += [f"review {i!r}: {k} must be true"
                   for k in REVIEW_TRUE if review.get(k) is not True]
        if not past_date(review.get("reviewed_on")):
            errors.append(f"review {i!r}: reviewed_on must be a non-future YYYY-MM-DD date")
    return errors


def load_registry(path):
    rows, sha = read_jsonl(path)
    if not rows:
        raise ValueError("registry is empty")
    fail([f"registry row {n}: needs exactly {sorted(REGISTRY_KEYS)}, non-empty strings, "
          "a non-train split and text containing words"
          for n, row in enumerate(rows, 1)
          if not isinstance(row, dict) or set(row) != REGISTRY_KEYS
          or not all(is_text(value) for value in row.values())
          or row["split"] not in SPLITS - {"train"} or not fold(row["text"])])
    fail(duplicate_ids(rows, "registry"))
    return rows, sha


def load_heldout(path, registry):
    """Return (eval items, file hash). Each item must match its registry entry."""
    items, sha = read_jsonl(path)
    if not items:
        raise ValueError(f"{path}: held-out file is empty")
    fail([f"{path} item {n}: {error}" for n, item in enumerate(items, 1)
          for error in item_errors(item, training=False)])
    known = {row["id"]: row for row in registry}
    fail(duplicate_ids(items, path) + [
        f"{path}: {item['id']!r} is not registered with the same family, split and text"
        for item in items
        if any(known.get(item["id"], {}).get(k) != item[k] for k in ("family", "split", "text"))])
    return items, sha


def overlap_errors(rows, reviews, registry):
    errors, seen = [], {}
    reserved = [(row, grams(row["text"])) for row in registry]
    for row in rows:
        same = seen.setdefault((fold(row["text"]), json.dumps(row["schema"], sort_keys=True)),
                               row["id"])
        if same != row["id"]:
            errors.append(f"row {row['id']!r}: same text and schema as {same!r}")
        mine = {"id": row["id"], "family": row["family"], "source": reviews[row["id"]]["source"]}
        row_grams = grams(row["text"])
        for held, held_grams in reserved:
            errors += [f"row {row['id']!r}: {k} matches reserved {held['id']!r}"
                       for k in mine if key(mine[k]) == key(held[k])]
            if near_duplicate(row_grams, held_grams):
                errors.append(f"row {row['id']!r}: text near-duplicates reserved {held['id']!r}")
    return errors


def preflight(args):
    """Return (rows, input hashes), or raise ValueError listing the problems."""
    rows, train_sha = read_jsonl(args.train)
    if not rows:
        raise ValueError("training corpus is empty")
    fail([f"train row {n}: {error}" for n, row in enumerate(rows, 1)
          for error in item_errors(row, training=True)])
    fail(duplicate_ids(rows, "train"))
    manifest, manifest_sha = read_json(args.manifest)
    fail(manifest_errors(manifest, rows, train_sha))
    registry, registry_sha = load_registry(args.registry)
    for path in args.heldout:
        load_heldout(path, registry)
    fail(overlap_errors(rows, manifest["reviews"], registry))
    print(f"Preflight passed: {len(rows)} rows, {len({r['family'] for r in rows})} families, "
          f"{sum(len(r['facts']) for r in rows)} facts, {len(registry)} reserved entries.")
    print("Reviews and hygiene are declarations; this does not prove absence of contamination.")
    return rows, {"train_sha256": train_sha, "manifest_sha256": manifest_sha,
                  "registry_sha256": registry_sha}


# ---------- scoring ----------

def read_answer(raw, ended, schema):
    """Return (facts, error) under infer.py's strict contract; nothing is repaired."""
    import infer
    try:
        if not ended:
            raise ValueError("truncated output: reached --max-new-tokens")
        data = json.loads(raw, object_pairs_hook=infer.unique_keys)
        return infer.check_facts(data, schema), None
    except (ValueError, RecursionError) as error:
        return None, f"{type(error).__name__}: {error}"


def score_report(items, records):
    """Score one call per item with score.py, which exits on bad gold or pairs."""
    import score
    rows = [score.score_item(item, "single", records) for item in items]
    return {"all": score.summarize(rows),
            "by_split": {split: score.summarize([r for r in rows if r["split"] == split])
                         for split in sorted({r["split"] for r in rows})},
            "per_item": rows}


# ---------- model ----------

def require_new(path):
    if path.exists():
        raise ValueError(f"{path} already exists; refusing to overwrite")
    if not path.parent.is_dir():
        raise ValueError(f"parent directory of {path} does not exist")


def infer_sha():
    import infer
    return hashlib.sha256(Path(infer.__file__).read_bytes()).hexdigest()


def runtime():
    return {name: version(name) for name in PACKAGES}


def load_tokenizer(revision):
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"  # must precede the import
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(MODEL, revision=revision, trust_remote_code=False)


def load_model(revision):
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise ValueError("a CUDA GPU with bfloat16 support is required")
    quantization = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16)
    return AutoModelForCausalLM.from_pretrained(
        MODEL, revision=revision, quantization_config=quantization, dtype=torch.bfloat16,
        device_map={"": 0}, trust_remote_code=False, use_safetensors=True)


def token_ids(tokenizer, text):
    return tokenizer(text, add_special_tokens=False)["input_ids"]


def prompt_ids(tokenizer, item):
    """Return the non-thinking generation prompt ids, shared by train and predict."""
    from infer import messages
    source = item["text"] + json.dumps(item["schema"], ensure_ascii=False)
    if any(token in source for token in tokenizer.get_added_vocab()):
        raise ValueError(f"{item['id']!r}: input contains a model control token")
    chat = messages({k: item[k] for k in ("text", "schema")})  # never gold or metadata
    if [m["role"] for m in chat] != ["system", "user"]:
        raise ValueError("infer.messages must return one system and one user message")
    return token_ids(tokenizer, tokenizer.apply_chat_template(
        chat, tokenize=False, add_generation_prompt=True, enable_thinking=False))


def encode(tokenizer, item, max_length):
    """Return (input ids, labels) with every prompt token masked from the loss."""
    from infer import target
    prompt = prompt_ids(tokenizer, item)
    answer = token_ids(tokenizer, target(item)) + [tokenizer.eos_token_id]
    length = len(prompt) + len(answer)
    if length > max_length:
        raise ValueError(f"{item['id']!r}: {length} tokens exceeds --max-length {max_length}")
    return prompt + answer, [-100] * len(prompt) + answer


def train(args):
    if not re.fullmatch(r"[0-9a-f]{40}", args.revision):
        raise ValueError("--revision must be a full 40-character lowercase commit SHA")
    if min(args.epochs, args.rank, args.accumulate, args.max_length) < 1 or not args.lr > 0:
        raise ValueError("training settings must be positive")
    output = Path(args.output)
    require_new(output)
    rows, hashes = preflight(args)
    hashes["infer_sha256"] = infer_sha()

    tokenizer = load_tokenizer(args.revision)
    data = [encode(tokenizer, row, args.max_length) for row in rows]

    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    model = load_model(args.revision)
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(
        model, use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False})
    model = get_peft_model(model, LoraConfig(
        task_type="CAUSAL_LM", r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"]))
    model.train()
    weights = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(weights, lr=args.lr, weight_decay=0.0)

    output.mkdir(mode=0o700)
    losses = []
    for epoch in range(args.epochs):
        random.shuffle(data)
        total = 0.0
        for start in range(0, len(data), args.accumulate):
            group = data[start:start + args.accumulate]
            for ids, labels in group:
                ids = torch.tensor([ids], device="cuda")
                labels = torch.tensor([labels], device="cuda")
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = model(input_ids=ids, attention_mask=torch.ones_like(ids),
                                 labels=labels).loss
                value = loss.item()
                if not math.isfinite(value):
                    raise RuntimeError("non-finite loss; no adapter saved")
                (loss / len(group)).backward()
                total += value
            torch.nn.utils.clip_grad_norm_(weights, 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        losses.append(total / len(data))
        print(f"epoch {epoch + 1}/{args.epochs}: mean training loss {losses[-1]:.4f}")

    # save_embedding_layers=False also avoids an extra Hub lookup while saving.
    model.save_pretrained(output / "adapter", save_embedding_layers=False)
    settings = {k: getattr(args, k)
                for k in ("epochs", "lr", "rank", "accumulate", "max_length", "seed")}
    record = {"model": MODEL, "revision": args.revision, **hashes, "rows": len(rows),
              "settings": settings, "training_loss": losses, "versions": runtime()}
    # Written last: predict treats a run without run.json as incomplete.
    with open(output / "run.json", "x", encoding="utf-8") as file:
        json.dump(record, file, indent=2)
    print(f"Saved {output}")


def predict(args):
    if args.max_new_tokens < 1:
        raise ValueError("--max-new-tokens must be positive")
    output = Path(args.output)
    metrics_path = Path(args.output + ".metrics.json")
    require_new(output)
    require_new(metrics_path)
    run, run_sha = read_json(Path(args.run) / "run.json")
    registry, registry_sha = load_registry(args.registry)
    if registry_sha != run["registry_sha256"]:
        raise ValueError("registry differs from the one enforced during training")
    if infer_sha() != run["infer_sha256"]:
        raise ValueError("infer.py differs from the one used for training")
    if runtime() != run["versions"]:
        raise ValueError(f"installed packages differ from the training run: {run['versions']}")
    items, input_sha = load_heldout(args.input, registry)
    labeled = any("facts" in item for item in items)
    if labeled:
        score_report(items, {})  # exits on bad gold or pairs before the model loads

    tokenizer = load_tokenizer(run["revision"])
    prompts = [prompt_ids(tokenizer, item) for item in items]

    import torch
    model = load_model(run["revision"])
    limit = model.config.max_position_embeddings
    fail([f"{item['id']!r}: prompt plus --max-new-tokens exceeds the model limit {limit}"
          for item, prompt in zip(items, prompts) if len(prompt) + args.max_new_tokens > limit])
    if not args.base:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(Path(args.run) / "adapter"))
    model.eval()

    mode = "base" if args.base else "adapter"
    records = {}  # keyed (id, call) for score.py; one call per item
    for item, prompt in zip(items, prompts):
        start = time.perf_counter()
        ids = torch.tensor([prompt], device="cuda")
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            generated = model.generate(
                input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=False,
                temperature=None, top_p=None, top_k=None, max_new_tokens=args.max_new_tokens,
                eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id)
        new = generated[0, len(prompt):].tolist()  # also waits for the GPU
        latency = time.perf_counter() - start
        ended = new[-1] == tokenizer.eos_token_id
        raw = tokenizer.decode(new[:-1] if ended else new, skip_special_tokens=False)
        facts, error = read_answer(raw, ended, item["schema"])
        records[item["id"], 0] = {
            "id": item["id"], "call": 0, "mode": mode, "raw": raw, "facts": facts, "error": error,
            "prompt_tokens": len(prompt), "output_tokens": len(new),
            "latency_s": round(latency, 3)}

    # Written only once every item is done, so no partial file looks complete.
    # ASCII escapes keep any model output writable.
    with open(output, "x", encoding="utf-8") as file:
        file.writelines(json.dumps(record) + "\n" for record in records.values())
    invalid = sum(record["error"] is not None for record in records.values())
    print(f"Wrote {len(records)} {mode} predictions to {output}; {invalid} invalid.")
    if labeled:
        report = {"mode": mode, "model": MODEL, "revision": run["revision"],
                  "run_sha256": run_sha, "input_sha256": input_sha,
                  "max_new_tokens": args.max_new_tokens, **score_report(items, records)}
        with open(metrics_path, "x", encoding="utf-8") as file:
            json.dump(report, file, indent=2)
        print(f"Wrote {metrics_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    data = argparse.ArgumentParser(add_help=False)
    data.add_argument("--train", required=True, help="human-approved training JSONL")
    data.add_argument("--manifest", required=True, help="review and hygiene JSON")
    data.add_argument("--registry", required=True, help="reserved-item JSONL")
    data.add_argument("--heldout", required=True, nargs="+",
                      help="eval JSONL files that must be fully registered")
    commands.add_parser("preflight", parents=[data]).set_defaults(run_command=preflight)

    sub = commands.add_parser("train", parents=[data])
    sub.add_argument("--revision", required=True, help="full commit SHA of " + MODEL)
    sub.add_argument("--output", required=True, help="new run directory")
    sub.add_argument("--epochs", type=int, default=3)
    sub.add_argument("--lr", type=float, default=1e-4)
    sub.add_argument("--rank", type=int, default=16)
    sub.add_argument("--accumulate", type=int, default=8)
    sub.add_argument("--max-length", type=int, default=4096)
    sub.add_argument("--seed", type=int, default=0)
    sub.set_defaults(run_command=train)

    sub = commands.add_parser("predict")
    sub.add_argument("--run", required=True, help="run directory created by train")
    sub.add_argument("--input", required=True, help="registered eval JSONL")
    sub.add_argument("--registry", required=True, help="the registry used for training")
    sub.add_argument("--output", required=True,
                     help="new predictions JSONL; labeled input also gets <output>.metrics.json")
    sub.add_argument("--base", action="store_true",
                     help="run the bare model at the run's revision, without its adapter")
    sub.add_argument("--max-new-tokens", type=int, default=2048)
    sub.set_defaults(run_command=predict)

    args = parser.parse_args()
    os.umask(0o077)  # outputs are readable by the owner only
    try:
        args.run_command(args)
    except (ValueError, OSError) as error:
        sys.exit(f"ERROR:\n{error}")


if __name__ == "__main__":
    main()
