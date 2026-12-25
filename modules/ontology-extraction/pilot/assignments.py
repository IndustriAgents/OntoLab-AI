#!/usr/bin/env python3
"""Issue two blind annotation packets, then validate and join the submissions.

Issue:     python assignments.py NATURAL_JSONL OUTDIR --seed 42
Validate:  python assignments.py validate OUTDIR SUB_A.json [SUB_B.json]
Join:      python assignments.py validate OUTDIR SUB_A.json SUB_B.json --join joined.jsonl

pairs.jsonl is read from the folder containing this script. Output:
  OUTDIR/A/, OUTDIR/B/   packet.json and annotate.html; send each annotator only their folder
  OUTDIR/private/        crosswalk.json; never send this to annotators

Allocation (50 assignments each):
  explore     30 items, one annotator each            15 A + 15 B
  confirm     20 items (2 per family), both A and B   20 A + 20 B
  confirm     10 items (1 per family), one annotator   5 A +  5 B
  diagnostic  10 pairs, one variant per annotator     10 A + 10 B

Submission format (the HTML page exports this):
  {"packet_id": "...", "annotator": "A", "annotations": [
    {"aid": "...", "decisions": {"p1": "facts"}, "note": "",
     "facts": [{"s": "...", "p": "p1", "o": "...", "e": "..."}]}]}
Each property's decision is "facts", "empty" (reviewed, nothing stated),
"unknown" (cannot decide) or null (not reviewed, which counts as missing).
The evidence quote e must contain both s and o.
"""
import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

PAIRS_FILE = Path(__file__).parent / "pairs.jsonl"
SPEC_FIELDS = ("definition", "domain", "range")
DECISIONS = ("facts", "empty", "unknown")
NUMBER = r"[+\-\u2212]?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)"
DATE_FORMATS = (
    "%Y", "%Y-%m", "%Y-%m-%d", "%Y/%m/%d", "%d/%m/%Y", "%m/%d/%Y", "%d.%m.%Y",
    "%d %B %Y", "%d %b %Y", "%B %d, %Y", "%b %d, %Y", "%B %d %Y", "%b %d %Y",
    "%B %Y", "%b %Y",
)


# ---------- reading and checking inputs ----------

def unique_keys(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate key in JSON object")
    return obj


def read_json(path):
    text = Path(path).read_text(encoding="utf-8-sig")
    return json.loads(text, object_pairs_hook=unique_keys)


def read_jsonl(path):
    rows = []
    with open(path, encoding="utf-8-sig") as lines:
        for n, line in enumerate(lines, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line, object_pairs_hook=unique_keys)
            except ValueError as err:
                raise ValueError(f"{path}, line {n}: {err}") from err
            if not isinstance(row, dict):
                raise ValueError(f"{path}, line {n}: expected a JSON object")
            rows.append(row)
    return rows


def filled(value):
    return isinstance(value, str) and bool(value.strip())


def require(ok, message):
    if not ok:
        raise ValueError(message)


def text_key(text):
    """Texts that differ only in case or whitespace count as the same text."""
    return " ".join(text.casefold().split())


def check_item(row):
    name = f"item {row.get('id')!r}"
    for field in ("id", "family", "split", "text"):
        require(filled(row.get(field)), f"{name}: {field} must be a non-empty string")
    schema = row.get("schema")
    require(isinstance(schema, dict) and schema, f"{name}: schema must be a non-empty object")
    for p, spec in schema.items():
        require(re.fullmatch(r"[A-Za-z][A-Za-z0-9_.:-]*", p), f"{name}: bad property key {p!r}")
        require(isinstance(spec, dict) and set(spec) == set(SPEC_FIELDS)
                and all(filled(v) for v in spec.values()),
                f"{name}: {p} needs exactly definition, domain and range")


def group_by(rows, field):
    groups = defaultdict(list)
    for row in sorted(rows, key=lambda r: r["id"]):
        groups[row[field]].append(row)
    return groups


def load_natural(path):
    everything = read_jsonl(path)
    rows = [r for r in everything if r.get("split") != "machine"]
    if len(rows) < len(everything):
        print(f"excluded {len(everything) - len(rows)} machine rows")
    sources, texts = set(), {}
    for row in rows:
        check_item(row)
        name = f"item {row['id']!r}"
        require(row["split"] in ("explore", "confirm"), f"{name}: unexpected split {row['split']!r}")
        doi = re.sub(r"^(https?://(dx\.)?doi\.org/|doi:\s*)", "", str(row.get("source", "")).strip().lower())
        require(re.fullmatch(r"10\.[0-9]{4,9}/\S+", doi), f"{name}: source must be a DOI")
        require(doi not in sources, f"{name}: source {doi} is used twice")
        require(doi not in row["text"].lower(), f"{name}: text reveals its DOI")
        sources.add(doi)
        key = text_key(row["text"])
        require(key not in texts, f"{name}: same text as item {texts.get(key)!r}")
        texts[key] = row["id"]
    families = {}
    for split in ("explore", "confirm"):
        families[split] = group_by([r for r in rows if r["split"] == split], "family")
        sizes = [len(g) for g in families[split].values()]
        require(sizes == [3] * 10, f"{split}: need 10 families of 3 items, got sizes {sizes}")
        for family, group in families[split].items():
            require(all(r["schema"] == group[0]["schema"] for r in group),
                    f"{split} family {family!r}: all items must have the same schema")
    shared = set(families["explore"]) & set(families["confirm"])
    require(not shared, f"families in both explore and confirm: {sorted(shared)}")
    return families


def load_pairs():
    rows = read_jsonl(PAIRS_FILE)
    for row in rows:
        check_item(row)
        require(set(row) == {"id", "family", "split", "pair", "text", "schema"}
                and filled(row["pair"]) and row["split"] == "diagnostic",
                f"diagnostic item {row['id']!r}: wrong fields or split")
    pairs = group_by(rows, "pair")
    require([len(g) for g in pairs.values()] == [2] * 10, "pairs.jsonl: need 10 pairs of 2 rows")
    texts = {}
    for name, (a, b) in pairs.items():
        key = text_key(a["text"])
        require(key not in texts, f"pair {name!r}: same text as pair {texts.get(key)!r}")
        texts[key] = name
        same =a["text"] == b["text"] and len(a["schema"]) == 1 and set(a["schema"]) == set(b["schema"])
        require(same, f"pair {name!r}: text and single property key must match")
        (one,), (two,) = a["schema"].values(), b["schema"].values()
        require(one["definition"] != two["definition"]
                and (one["domain"], one["range"]) == (two["domain"], two["range"]),
                f"pair {name!r}: only the definition may differ")
    return pairs


# ---------- issuing packets ----------

def allocate(families, pairs, rng):
    packs = {"A": [], "B": []}

    def shuffled(groups):
        names = sorted(groups)
        rng.shuffle(names)
        for i, name in enumerate(names):
            first, second = "AB" if i % 2 == 0 else "BA"
            yield list(groups[name]), packs[first], packs[second]

    for rows, first, second in shuffled(families["explore"]):
        rng.shuffle(rows)
        first += rows[:2]
        second += rows[2:]
    for rows, first, second in shuffled(families["confirm"]):
        rng.shuffle(rows)
        first += rows  # rows[:2] are the independent repeats
        second += rows[:2]
    for (one, two), first, second in shuffled(pairs):  # each variant goes to A five times
        first.append(one)
        second.append(two)
    for pack in packs.values():
        rng.shuffle(pack)
    return packs


def packet_hash(items):
    data = json.dumps(items, sort_keys=True).encode("utf-8")
    return hashlib.sha256(data).hexdigest()[:16]


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def make_html(packet):
    data = json.dumps(packet)  # ASCII only; <, > and & are escaped so data cannot close the script tag
    for char in "<>&":
        data = data.replace(char, f"\\u{ord(char):04x}")
    return HTML.replace("__PACKET__", data)


def issue(natural_path, outdir, seed):
    families, pairs = load_natural(natural_path), load_pairs()
    rows = [r for groups in (*families.values(), pairs) for g in groups.values() for r in g]
    require(len({r["id"] for r in rows}) == len(rows), "item ids must be unique")
    natural = {text_key(r["text"]): r["id"] for r in rows if r["split"] != "diagnostic"}
    for name, (one, _) in pairs.items():
        key = text_key(one["text"])
        require(key not in natural, f"pair {name!r}: same text as natural item {natural.get(key)!r}")
    require(not outdir.exists() or not any(outdir.iterdir()), f"{outdir} is not empty")

    rng = random.Random(seed)
    packs = allocate(families, pairs, rng)
    times_used = Counter(r["id"] for pack in packs.values() for r in pack)
    crosswalk = {"seed": seed, "packets": {}, "assignments": []}
    for who, pack in packs.items():
        items = []
        for position, row in enumerate(pack, 1):
            aid = f"{who}-{rng.getrandbits(48):012x}"
            # Copy only allowed fields, so nothing else can leak into a packet.
            schema = {p: {f: spec[f] for f in SPEC_FIELDS} for p, spec in row["schema"].items()}
            items.append({"aid": aid, "text": row["text"], "schema": schema})
            crosswalk["assignments"].append({
                "aid": aid, "annotator": who, "position": position, "id": row["id"],
                "split": row["split"], "family": row["family"], "source": row.get("source"),
                "pair": row["pair"] if row["split"] == "diagnostic" else None,
                "repeat": times_used[row["id"]] == 2,
            })
        require(len({i["aid"] for i in items}) == 50, "expected 50 unique assignments; try another seed")
        packet = {"packet_id": packet_hash(items), "annotator": who, "items": items}
        crosswalk["packets"][who] = packet["packet_id"]
        folder = outdir / who
        folder.mkdir(parents=True)
        write_json(folder / "packet.json", packet)
        (folder / "annotate.html").write_text(make_html(packet), encoding="utf-8")
    (outdir / "private").mkdir()
    write_json(outdir / "private" / "crosswalk.json", crosswalk)
    print(f"issued packets A and B (50 assignments each) in {outdir}")


# ---------- validating submissions ----------

def literal_ok(value, kind):
    if kind == "integer":
        return bool(re.fullmatch(NUMBER, value))
    if kind == "decimal":
        return bool(re.fullmatch(NUMBER + r"(?:\.[0-9]+)?(?:[eE][+\-\u2212]?[0-9]+)?", value))
    if kind == "date":
        value = re.sub(r"(?<=[0-9])(st|nd|rd|th)\b", "", value)     # 5th March 2031
        value = re.sub(r"\b([A-Za-z]{3,4})\.", r"\1", value)        # Mar. 2031
        value = re.sub(r"\bSept\b", "Sep", value)
        for fmt in DATE_FORMATS:
            try:
                datetime.strptime(value, fmt)
                return True
            except ValueError:
                pass
        return False
    return True  # string or entity type


def check_annotation(item, ann):
    text, schema = item["text"], item["schema"]
    decisions, facts = ann["decisions"], ann["facts"]
    if not isinstance(decisions, dict) or set(decisions) != set(schema):
        return ["decisions must cover exactly the schema properties"], []
    if not isinstance(facts, list) or not isinstance(ann["note"], str):
        return ["facts must be a list and note a string"], []

    errors, warnings, counts, triples = [], [], Counter(), set()
    for n, fact in enumerate(facts, 1):
        if (not isinstance(fact, dict) or set(fact) != {"s", "p", "o", "e"}
                or not all(isinstance(v, str) for v in fact.values())):
            errors.append(f"fact {n}: needs exactly the strings s, p, o, e")
            continue
        p = fact["p"]
        if p not in schema:
            errors.append(f"fact {n}: unknown property {p!r}")
            continue
        counts[p] += 1
        for key in "soe":
            value = fact[key]
            if not value.strip():
                errors.append(f"fact {n}: {key} is empty")
            elif value != value.strip():
                errors.append(f"fact {n}: {key} has surrounding whitespace")
            elif value not in text:
                errors.append(f"fact {n}: {key} is not an exact copy from the text: {value!r}")
            elif key != "e":
                if value not in fact["e"]:
                    errors.append(f"fact {n}: {key} does not appear in the evidence quote")
                if not re.search(rf"(?<!\w){re.escape(value)}(?!\w)", text):
                    warnings.append(f"fact {n}: {key} starts or ends inside a word: {value!r}")
        kind = schema[p]["range"].lower()
        if fact["o"].strip() and not literal_ok(fact["o"], kind):
            errors.append(f"fact {n}: {fact['o']!r} is not a valid {kind}")
        triple = (fact["s"], p, fact["o"])
        if triple in triples:
            errors.append(f"fact {n}: duplicate of an earlier s, p, o")
        triples.add(triple)

    for p, decision in decisions.items():
        if decision is None:
            errors.append(f"{p}: not reviewed (missing, not empty)")
        elif decision not in DECISIONS:
            errors.append(f"{p}: invalid decision {decision!r}")
        elif (decision == "facts") != (counts[p] > 0):
            errors.append(f"{p}: decision is {decision!r} but {counts[p]} facts were given")
        elif decision == "unknown" and not ann["note"].strip():
            errors.append(f"{p}: unknown needs an explanation in the note")
    return errors, warnings


def check_submission(packet, sub):
    if set(sub) != {"packet_id", "annotator", "annotations"} or not isinstance(sub["annotations"], list):
        return ["needs exactly packet_id, annotator and an annotations list"], []
    errors, warnings, seen = [], [], set()
    if sub["packet_id"] != packet["packet_id"]:
        errors.append("packet_id does not match the issued packet")
    items = {item["aid"]: item for item in packet["items"]}
    for n, ann in enumerate(sub["annotations"], 1):
        if not isinstance(ann, dict) or set(ann) != {"aid", "decisions", "facts", "note"}:
            errors.append(f"annotation {n}: needs exactly aid, decisions, facts and note")
            continue
        aid = ann["aid"]
        if not isinstance(aid, str) or aid not in items:
            errors.append(f"annotation {n}: aid {aid!r} was not issued")
            continue
        if aid in seen:
            errors.append(f"{aid}: annotated more than once")
            continue
        seen.add(aid)
        bad, doubtful = check_annotation(items[aid], ann)
        errors += [f"{aid}: {message}" for message in bad]
        warnings += [f"{aid}: {message}" for message in doubtful]
    errors += [f"{aid}: missing annotation" for aid in items if aid not in seen]
    return errors, warnings


def join(crosswalk, packets, subs):
    """One record per source item, holding its one or two annotations."""
    items = {i["aid"]: i for packet in packets.values() for i in packet["items"]}
    anns = {a["aid"]: a for sub in subs.values() for a in sub["annotations"]}
    records = {}
    for row in crosswalk["assignments"]:
        aid = row["aid"]
        record = records.setdefault(row["id"], {
            **{k: row[k] for k in ("id", "split", "family", "source", "pair")},
            "text": items[aid]["text"], "schema": items[aid]["schema"],
            "status": "single", "annotations": [],
        })
        record["annotations"].append({"annotator": row["annotator"], **anns[aid]})
    for record in records.values():
        if len(record["annotations"]) == 2:
            one, two = ((a["decisions"], {(f["s"], f["p"], f["o"]) for f in a["facts"]})
                        for a in record["annotations"])
            record["status"] = "agree" if one == two else "disagree"
    return [records[key] for key in sorted(records)]


def validate(outdir, paths, join_path):
    crosswalk = read_json(outdir / "private" / "crosswalk.json")
    packets = {who: read_json(outdir / who / "packet.json") for who in "AB"}
    for who, packet in packets.items():
        require(packet_hash(packet["items"]) == packet["packet_id"] == crosswalk["packets"][who],
                f"issued packet {who} has been changed")
    subs, ok = {}, True
    for path in paths:
        sub = read_json(path)
        who = sub.get("annotator") if isinstance(sub, dict) else None
        require(who in ("A", "B"), f"{path}: annotator must be A or B")
        require(who not in subs, f"{path}: second submission for annotator {who}")
        subs[who] = sub
        errors, warnings = check_submission(packets[who], sub)
        for label, messages in (("ERROR", errors), ("warning", warnings)):
            for message in messages:
                print(f"{who} {label}: {message}")
        print(f"{who}: {'INVALID' if errors else 'valid'}, {len(errors)} errors, {len(warnings)} warnings")
        ok = ok and not errors
    if join_path and ok:
        require(len(subs) == 2, "--join needs submissions from both A and B")
        records = join(crosswalk, packets, subs)
        with open(join_path, "x", encoding="utf-8") as out:  # never overwrites
            for record in records:
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"joined {len(records)} items into {join_path}")
    elif join_path:
        print("not joined: fix the errors first")
    return ok


# ---------- annotation page ----------

HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Annotation packet</title>
<style>
body { font: 16px/1.5 system-ui, sans-serif; max-width: 60rem; margin: 1rem auto; padding: 0 1rem; color: #222; }
button, select { font: inherit; }
#passage { white-space: pre-wrap; overflow-wrap: anywhere; font: inherit; background: #f5f5f0; border: 1px solid #bbb;
  padding: 1rem; position: sticky; top: 0; max-height: 45vh; overflow: auto; }
fieldset { margin: 1rem 0; border: 1px solid #bbb; }
label { margin-right: 1.2rem; }
.fact { border-left: 3px solid #668; margin: .7rem 0; padding-left: .7rem; }
.value { margin-left: .5rem; white-space: pre-wrap; overflow-wrap: anywhere; background: #eef; }
#problems { color: #a00; }
textarea { width: 100%; box-sizing: border-box; font: inherit; }
</style>
</head>
<body>
<h1 id="title"></h1>
<details open>
<summary>Instructions</summary>
<ul>
<li>Work alone. Use only the passage and the definition shown, not outside knowledge. Property names are arbitrary, so read every definition, including its direction.</li>
<li>Choose one answer for each property. <b>Facts found</b>: record every fact that fits. <b>None stated</b>: you read the passage and it states no such fact. <b>Unknown</b>: you cannot decide, or a stated value cannot be recorded in the required form; you must say why in the note.</li>
<li>Record only facts the passage explicitly states; do not infer any. Leave out negated, planned or speculative claims unless the definition asks for them.</li>
<li>To fill a field, select words in the passage, then click the field's button.</li>
<li>Subject and value: select the shortest full name, not a pronoun. Record each subject and value combination once.</li>
<li>Evidence: select one continuous quote that explicitly states the fact. It must contain both the subject and the value exactly as you recorded them; if they are in different sentences, select everything from one to the other.</li>
<li>Integer and decimal: select only the number, without its unit. Date: select the whole date. If a number is spelled out in words, choose Unknown and explain in the note.</li>
<li>Export a draft regularly. You can load it later to continue. When everything is complete, export and return the JSON file.</li>
</ul>
</details>
<p>
<button id="prev">Previous</button>
<select id="jump" aria-label="Go to item"></select>
<button id="next">Next</button>
<button id="export">Export JSON</button>
<label>Load saved JSON <input id="load" type="file" accept=".json,application/json"></label>
</p>
<p id="progress"></p>
<pre id="passage"></pre>
<div id="form"></div>
<p><label for="note">Note (required if any answer is Unknown, otherwise optional)</label><textarea id="note" rows="2"></textarea></p>
<p id="problems" role="status"></p>
<script id="packet" type="application/json">__PACKET__</script>
<script>
"use strict";
const $ = id => document.getElementById(id);
const packet = JSON.parse($("packet").textContent);
const STORE = "annotations-" + packet.packet_id;
const CHOICES = {facts: "Facts found", empty: "None stated", unknown: "Unknown"};
const FIELDS = {s: "Subject", o: "Value", e: "Evidence"};
let state = blank(), at = 0;

// All packet text goes through textContent, never innerHTML.
function el(tag, text, props) {
  const node = document.createElement(tag);
  if (text != null) node.textContent = text;
  return Object.assign(node, props);
}

function blank() {
  return packet.items.map(item => ({
    aid: item.aid,
    decisions: Object.fromEntries(Object.keys(item.schema).map(p => [p, null])),
    facts: [],
    note: ""
  }));
}

function submission() {
  return {packet_id: packet.packet_id, annotator: packet.annotator, annotations: state};
}

function restore(sub) {
  if (!sub || sub.packet_id !== packet.packet_id || !Array.isArray(sub.annotations))
    throw new Error("this file does not belong to this packet");
  const saved = new Map(sub.annotations.map(a => [a.aid, a]));
  const next = blank();
  for (const ann of next) {
    const old = saved.get(ann.aid);
    if (!old) continue;
    for (const p of Object.keys(ann.decisions))
      if (Object.hasOwn(CHOICES, old.decisions[p])) ann.decisions[p] = old.decisions[p];
    ann.facts = old.facts.filter(f => Object.hasOwn(ann.decisions, f.p))
      .map(f => ({s: String(f.s), p: f.p, o: String(f.o), e: String(f.e)}));
    ann.note = String(old.note || "");
  }
  state = next;
}

const NUMBERS = {
  integer: /^[+\-\u2212]?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)$/,
  decimal: /^[+\-\u2212]?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?(?:[eE][+\-\u2212]?[0-9]+)?$/
};

function problems(ann) {
  const item = packet.items.find(i => i.aid === ann.aid);
  return Object.entries(ann.decisions).flatMap(([p, decision]) => {
    const facts = ann.facts.filter(f => f.p === p);
    const number = NUMBERS[item.schema[p].range.toLowerCase()];
    if (!decision) return [p + ": not reviewed"];
    if (decision === "facts" && !facts.length) return [p + ": add a fact"];
    if (decision !== "facts" && facts.length) return [p + ": facts entered but answer is not Facts found"];
    if (decision === "unknown" && !ann.note.trim()) return [p + ": explain Unknown in the note"];
    if (facts.some(f => !f.s.trim() || !f.o.trim() || !f.e.trim())) return [p + ": incomplete fact"];
    if (facts.some(f => [f.s, f.o, f.e].some(v => v !== v.trim() || !item.text.includes(v))))
      return [p + ": every field must be an exact copy from the passage"];
    if (number && facts.some(f => !number.test(f.o))) return [p + ": value must be only the number"];
    if (facts.some(f => !f.e.includes(f.s) || !f.e.includes(f.o)))
      return [p + ": evidence must contain both subject and value"];
    if (new Set(facts.map(f => JSON.stringify([f.s, f.o]))).size < facts.length)
      return [p + ": duplicate fact"];
    return [];
  });
}

// Slice the original string so that copies are always exact.
function selectedText() {
  const node = $("passage").firstChild, selection = getSelection();
  if (!selection.rangeCount || selection.isCollapsed) return "";
  const range = selection.getRangeAt(0);
  if (!range.intersectsNode(node)) return "";
  const start = range.startContainer === node ? range.startOffset : 0;
  const end = range.endContainer === node ? range.endOffset : node.length;
  return node.data.slice(start, end).trim();
}

function saveAndRefresh() {
  try { localStorage.setItem(STORE, JSON.stringify(submission())); } catch (err) { /* export still works */ }
  const open = state.map(a => problems(a).length > 0);
  [...$("jump").options].forEach((option, i) => {
    option.textContent = "Item " + (i + 1) + (open[i] ? "" : " \u2713");
  });
  $("progress").textContent = open.filter(x => !x).length + " of " + state.length + " items complete";
  $("problems").textContent = problems(state[at]).join("; ");
}

function factBox(fact, n) {
  const ann = state[at], box = el("div", null, {className: "fact"});
  for (const [key, name] of Object.entries(FIELDS)) {
    const line = el("div"), button = el("button", "Set " + name.toLowerCase());
    button.onmousedown = event => event.preventDefault();  // keep the text selection
    button.onclick = () => {
      const text = selectedText();
      if (!text) { alert("Select words in the passage first."); return; }
      fact[key] = text;
      renderForm();
    };
    line.append(button, el("span", fact[key] || "(not set)", {className: "value"}));
    box.append(line);
  }
  const remove = el("button", "Remove fact " + n);
  remove.onclick = () => { ann.facts.splice(ann.facts.indexOf(fact), 1); renderForm(); };
  box.append(remove);
  return box;
}

function renderForm() {
  const ann = state[at], schema = packet.items[at].schema;
  $("form").replaceChildren(...Object.entries(schema).map(([p, spec]) => {
    const box = el("fieldset");
    box.append(el("legend", p + ": " + spec.domain + " \u2192 " + spec.range), el("p", spec.definition));
    const facts = ann.facts.filter(f => f.p === p);
    const addFact = () => ann.facts.push({s: "", p: p, o: "", e: ""});
    for (const [value, name] of Object.entries(CHOICES)) {
      const radio = el("input", null, {type: "radio", name: "decision-" + p, checked: ann.decisions[p] === value});
      radio.onchange = () => {
        if (value === "facts") {
          if (!facts.length) addFact();
        } else if (facts.length) {
          if (!confirm("Delete the facts entered for " + p + "?")) { renderForm(); return; }
          ann.facts = ann.facts.filter(f => f.p !== p);
        }
        ann.decisions[p] = value;
        renderForm();
      };
      const label = el("label");
      label.append(radio, " " + name);
      box.append(label);
    }
    facts.forEach((fact, i) => box.append(factBox(fact, i + 1)));
    if (ann.decisions[p] === "facts") {
      const add = el("button", "Add fact");
      add.onclick = () => { addFact(); renderForm(); };
      box.append(add);
    }
    return box;
  }));
  saveAndRefresh();
}

function show(i) {
  at = Math.max(0, Math.min(i, state.length - 1));
  $("jump").value = String(at);
  $("passage").textContent = packet.items[at].text;
  $("passage").scrollTop = 0;
  $("note").value = state[at].note;
  $("prev").disabled = at === 0;
  $("next").disabled = at === state.length - 1;
  renderForm();
}

function exportJSON() {
  const open = state.flatMap((ann, i) => problems(ann).length ? [i + 1] : []);
  if (open.length && !confirm("Incomplete or invalid items: " + open.join(", ") + ". Export as a draft?")) return;
  const url = URL.createObjectURL(new Blob([JSON.stringify(submission(), null, 2)], {type: "application/json"}));
  const name = "annotations_" + packet.annotator + (open.length ? "_draft" : "") + ".json";
  const link = el("a", null, {href: url, download: name});
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 10000);
}

$("title").textContent = "Annotation packet " + packet.annotator;
packet.items.forEach((item, i) => $("jump").append(el("option", "", {value: String(i)})));
$("jump").onchange = () => show(Number($("jump").value));
$("prev").onclick = () => show(at - 1);
$("next").onclick = () => show(at + 1);
$("export").onclick = exportJSON;
$("note").oninput = () => { state[at].note = $("note").value; saveAndRefresh(); };
$("load").onchange = async event => {
  const file = event.target.files[0];
  if (!file) return;
  try {
    const sub = JSON.parse(await file.text());
    if (confirm("Replace the current answers with this file?")) { restore(sub); show(0); }
  } catch (err) {
    alert("Could not load the file: " + err.message);
  }
  event.target.value = "";
};
try {
  const saved = localStorage.getItem(STORE);
  if (saved) restore(JSON.parse(saved));
} catch (err) { /* start fresh */ }
show(0);
</script>
</body>
</html>
"""


# ---------- command line ----------

def main():
    argv = sys.argv[1:]
    try:
        if argv[:1] == ["validate"]:
            parser = argparse.ArgumentParser(prog="assignments.py validate")
            parser.add_argument("outdir", type=Path)
            parser.add_argument("submissions", nargs="+", type=Path)
            parser.add_argument("--join", type=Path, metavar="JOINED_JSONL")
            args = parser.parse_args(argv[1:])
            sys.exit(0 if validate(args.outdir, args.submissions, args.join) else 1)
        parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
        parser.add_argument("natural", type=Path, metavar="NATURAL_JSONL")
        parser.add_argument("outdir", type=Path, metavar="OUTDIR")
        parser.add_argument("--seed", type=int, default=42)
        args = parser.parse_args(argv)
        issue(args.natural, args.outdir, args.seed)
    except (ValueError, OSError) as err:
        sys.exit(f"error: {err}")


if __name__ == "__main__":
    main()
