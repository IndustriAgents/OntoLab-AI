"""Ontology edits whose correct answers follow by rule.

Each edit maps (schema, facts) to a new (schema, facts) for the same passage. No model is involved.
  permute  property contents move to other keys     -> facts follow their property
  reverse  subject and object trade places          -> s and o swap (named ranges only)
  remove   one property disappears                  -> its facts disappear
  merge    two properties become an either/or one   -> their facts are combined
  reword   verb phrase written as a full sentence   -> facts unchanged
"""
import json
import random
import re

LITERAL = {"integer", "decimal", "date", "string", "number", "boolean"}


def named(d):
    return d["range"] not in LITERAL and d["domain"] not in LITERAL


def sentence(d):
    text = d["definition"].strip()
    if re.search(r"\bsubject\b", text) and re.search(r"\bobject\b", text):
        return text
    return f"The subject {d['domain'].lower()} {text.rstrip('.')} the object {d['range'].lower()}."


def unique(facts):
    out = []
    for f in facts:
        g = {k: f[k] for k in "spo"}
        if g not in out:
            out.append(g)
    return out


def reword(schema, facts, rng=None):
    return {k: {**d, "definition": sentence(d)} for k, d in schema.items()}, unique(facts)


def permute(schema, facts, rng):
    keys = list(schema)
    order = keys[:]
    while order == keys and len(keys) > 1:
        rng.shuffle(order)
    # order[i] is the old property now stored under keys[i]
    new = {old: key for key, old in zip(keys, order)}
    return ({key: dict(schema[old]) for key, old in zip(keys, order)},
            unique({**f, "p": new[f["p"]]} for f in facts))


def flip(d):
    swap = {"subject": "object", "object": "subject"}
    text = re.sub(r"\b(subject|object)\b", lambda m: swap[m.group(1)], sentence(d))
    return {"definition": text, "domain": d["range"], "range": d["domain"]}


def reverse(schema, facts, rng, share=1.0):
    chosen = {k for k, d in schema.items() if named(d) and rng.random() < share}
    return ({k: flip(d) if k in chosen else dict(d) for k, d in schema.items()},
            unique({"s": f["o"], "p": f["p"], "o": f["s"]} if f["p"] in chosen else f for f in facts))


def renumber(schema, facts, new):
    return schema, unique({**f, "p": new[f["p"]]} for f in facts if f["p"] in new)


def remove(schema, facts, rng):
    gone = rng.choice(list(schema))
    kept = [k for k in schema if k != gone]
    new = {old: f"p{i}" for i, old in enumerate(kept, 1)}
    return renumber({new[k]: dict(schema[k]) for k in kept}, facts, new)


def merge(schema, facts, rng):
    options = [k for k, d in schema.items() if named(d)]
    if len(options) < 2:
        return None
    a, b = sorted(rng.sample(options, 2), key=list(schema).index)
    x, y = schema[a], schema[b]

    def either(u, v):
        return u if u == v else f"{u} or {v}"

    joined = {"definition": f"Either of these holds. (a) {sentence(x)} (b) {sentence(y)}",
              "domain": either(x["domain"], y["domain"]), "range": either(x["range"], y["range"])}
    kept = [k for k in schema if k != b]
    new = {old: f"p{i}" for i, old in enumerate(kept, 1)}
    out = {new[k]: joined if k == a else dict(schema[k]) for k in kept}
    new[b] = new[a]
    return renumber(out, facts, new)


EDITS = {"reword": reword, "permute": permute, "reverse": reverse, "remove": remove, "merge": merge}


def apply(name, item, seed, facts=None):
    """Same seed gives the same edit, so predictions and references can be mapped alike."""
    rng = random.Random(f"{seed}:{name}:{item['id']}")
    return EDITS[name](item["schema"], item["facts"] if facts is None else facts, rng)


def load(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]
