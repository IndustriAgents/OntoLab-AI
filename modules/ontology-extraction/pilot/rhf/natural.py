"""Diagnostic only. Map multiword surface forms to single IDs before the frozen RHF prompt."""
import re

from data import mentions, require

# Simple English scientific noun heuristic, designed on inspection of the stress set.
# Includes binomial names, capitalized phrases and geographic feature types.
PHRASE = re.compile(
    r"\b[A-Z][a-z]{2,}(?: [A-Z][a-z]{2,}){0,2}"
    r"(?: (?:river|basin|lake|bay|sea|creek|falls|island|mountain|glacier|valley|strait|"
    r"[a-z]{2,}(?:us|is|um|ae|ii|ata|osa|orum|ensis|es|i)|[a-z]or))?\b"
)
ALIAS = ['Alfa','Bravo','Charlie','Delta']


def propose(text):
    spans = []
    for m in PHRASE.finditer(text):
        if text[:m.start()].rstrip()[-1:] in '.!?':
            continue
        if m.group() not in spans:
            spans.append(m.group())
    return spans[:4]


def multiword(row):
    spans = propose(row['text'])
    encode = dict(zip(spans,ALIAS))
    require(spans and all(a not in row['text'] for a in ALIAS), 'unsupported alias')
    text = PHRASE.sub(lambda m: encode.get(m.group(), m.group().lower()),row['text'])
    require(set(mentions(text))==set(encode.values()),'unexpected mention')
    # Unreachable reference spans remain as false negatives.
    facts = [[encode.get(a,a),p,encode.get(o,o)] for a,p,o in row['facts']]
    return dict(row,text=text,facts=facts), {v:k for k,v in encode.items()}
