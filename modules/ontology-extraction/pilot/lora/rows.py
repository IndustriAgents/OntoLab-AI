"""Prompts and answers shared by training and prediction.

An extraction row is {"id", "family", "text", "schema", "facts"}; a checker row is
{"key", "system", "user", "answer"}. Prediction never reads "facts" or "answer".
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import compact


def load(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def save(path, rows):
    with open(path, "w", encoding="utf-8") as handle:
        handle.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


def messages(row):
    if "user" in row:
        return [{"role": "system", "content": row["system"]}, {"role": "user", "content": row["user"]}]
    return compact.request({"text": row["text"], "schema": row["schema"]}, "example")["messages"]


def prompt(tokenizer, row):
    return tokenizer.apply_chat_template(messages(row), tokenize=False, add_generation_prompt=True,
                                         enable_thinking=False)


def answer(row):
    """Checker rows: yes or no. Extraction rows: pairs per property, in order of appearance."""
    if "user" in row:
        return row["answer"]
    text, out = row["text"], {}
    for key in row["schema"]:
        pairs = {(f["s"], f["o"]) for f in row["facts"] if f["p"] == key}
        pairs = sorted(pairs, key=lambda x: (min(text.find(x[0]), text.find(x[1])),
                                             text.find(x[0]), text.find(x[1]), x))
        out[key] = [list(pair) for pair in pairs[:compact.MAX_PAIRS]]
    return json.dumps(out, ensure_ascii=False)


def parse(raw, row):
    return compact.parse(raw, row, "example")
