"""Surface candidates from the passage, with conservative normalization back to source."""

from collections import defaultdict
import re
import json
import unicodedata

from package import evidence, surface_offsets

TOKEN = re.compile(r"\w+(?:[-‑–−’'/·+.]\w+)*")
STOP = set(
    (
        "a an the this that those these their our its it they we which who was were is are "
        "can could would should may has had have been be as by on at in from for of to with "
        "between due through among into during and or but than using used showed found "
        "significantly"
    ).split()
)
BREAK = set("was were is are could would should has had have been showed found".split())


def phrases(text):
    """Overlapping lexical windows. This is a search index, not a list of entity predictions."""
    words = list(TOKEN.finditer(text))
    result = set()
    for i, first in enumerate(words):
        if first[0].lower() in STOP:
            continue
        for j in range(i, min(i + 12, len(words))):
            last = words[j]
            if j > i:
                gap = text[words[j - 1].end() : last.start()]
                initial = len(words[j - 1][0]) == 1 and words[j - 1][0].isupper()
                if not (
                    gap.isspace()
                    or gap in (", ", " (", ") ", "% ")
                    or (gap == ". " and initial)
                ):
                    break
            if last[0].lower() in BREAK:
                break
            if last[0].lower() not in STOP:
                value = text[first.start() : last.end()]
                if value.count("(") == value.count(")"):
                    result.add(value)
                elif value.count("(") == value.count(")") + 1 and text[
                    last.end() :
                ].startswith(")"):
                    result.add(value + ")")
    return result


def normalized_span(value):
    return re.sub(r"[\s‑–-]+", " ", unicodedata.normalize("NFC", value).casefold())


def clean(value):
    value = value.strip(" \t\r\n\"'“”`*")
    return re.sub(r"^(?:the|an|a)\s+", "", value, flags=re.I)


def align(text, index, value):
    name = clean(value)
    if not name or name.casefold() in STOP:
        return None
    if surface_offsets(text, name):
        return name
    choices = index.get(normalized_span(name), set())
    return next(iter(choices)) if len(choices) == 1 else None


def expand(text, name):
    """Expand a unique, explicitly parenthesized initialism using source words."""
    if not name or not re.fullmatch(r"[A-Z]{2,6}s?", name):
        return name
    initials = name.removesuffix("s")
    results = set()
    for match in re.finditer(r"\s+\(" + re.escape(name) + r"\)", text):
        prefix = text[: match.start()]
        words = list(re.finditer(r"\w+", prefix))
        letters = ""
        for word in reversed(words[-2 * len(initials) :]):
            value = prefix[word.start() :]
            if not re.fullmatch(r"[\w ‑–-]+", value):
                break
            if word[0].lower() not in ("of", "for", "the", "and", "in"):
                letters = word[0][0].upper() + letters
            if letters == initials:
                results.add(value)
                break
            if not initials.endswith(letters):
                break
    return next(iter(results)) if len(results) == 1 else name


def answer_lines(answer):
    raw = answer["raw"].strip()
    if answer.get("format") != "json":
        return raw.splitlines()
    raw = raw.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    try:
        values = json.loads(raw)
    except ValueError:
        # Keep only individually complete JSON triples from truncated arrays.
        if not answer["capped"] or not raw.startswith("[["):
            return ["INVALID"]
        values = []
        for match in re.finditer(r"\[[^\[\]]+\]", raw):
            try:
                values.append(json.loads(match[0]))
            except ValueError:
                continue
        if not values:
            return ["INVALID"]
    if not isinstance(values, list):
        return ["INVALID"]
    return [
        "|".join(map(str, v))
        if isinstance(v, list)
        and len(v) == 3
        and isinstance(v[0], str)
        and isinstance(v[2], str)
        and isinstance(v[1], (str, int))
        and "|" not in "".join(map(str, v))
        else "INVALID"
        for v in values
    ]


def parse(text, properties, answer):
    index = defaultdict(set)
    for name in phrases(text):
        index[normalized_span(name)].add(name)
    accepted = {}
    rejected = 0
    for line in answer_lines(answer):
        if line.strip().upper() in ("NONE", "NONE.", "", "```"):
            continue
        # A new sample invented after the answer cannot supply facts.
        if line.strip().lower().startswith(("text:", "example:", "schema:")):
            break
        parts = line.strip().strip("|").split("|")
        if len(parts) != 3:
            rejected += 1
            continue
        s, p, o = parts
        m = re.fullmatch(r"\s*[pP]?([1-9]\d?)\s*", p)
        definitions = [prop.split("|")[1].casefold() for prop in properties]
        name = p.strip().casefold()
        code = (
            int(m[1])
            if m
            else definitions.index(name) + 1
            if definitions.count(name) == 1
            else 0
        )
        s = align(text, index, re.sub(r"^\s*(?:[-*]|\d+\.)\s+", "", s))
        o = align(text, index, o) or align(text, index, o.rstrip().removesuffix("."))
        if not (1 <= code <= len(properties) and s and o and s != o):
            rejected += 1
            continue
        try:
            location = evidence(text, s, o)
        except ValueError:
            rejected += 1
            continue
        a, b = expand(text, s), expand(text, o)
        if (a, b) != (s, o) and a != b:
            try:
                location = evidence(text, a, b)
                s, o = a, b
            except ValueError:
                pass
        accepted[s, code, o] = location
    return accepted, rejected
