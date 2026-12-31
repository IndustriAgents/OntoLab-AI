"""Prompts and answers shared by training and prediction.

A row is {"id", "family", "text", "schema", "facts"}. Prediction never reads "facts".
"""
import json

import prompt_format


def load(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def save(path, rows):
    with open(path, "w", encoding="utf-8") as handle:
        handle.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


def messages(row):
    return prompt_format.request(row)


def prompt(tokenizer, row):
    return tokenizer.apply_chat_template(messages(row), tokenize=False, add_generation_prompt=True,
                                         enable_thinking=False)


def answer(row):
    """Pairs per property, in order of appearance."""
    text, out = row["text"], {}
    for key in row["schema"]:
        pairs = {(f["s"], f["o"]) for f in row["facts"] if f["p"] == key}
        pairs = sorted(pairs, key=lambda x: (min(text.find(x[0]), text.find(x[1])),
                                             text.find(x[0]), text.find(x[1]), x))
        out[key] = [list(pair) for pair in pairs[:prompt_format.MAX_PAIRS]]
    return json.dumps(out, ensure_ascii=False)


def parse(raw, row):
    return prompt_format.parse(raw, row)
