"""Schema-conditioned RHF as constrained, multi-label next-token prediction."""
import re
from data import LETTERS, PROPS, mentions, require


def render(text, schema):
    names = mentions(text)
    require(1 <= len(names) <= len(LETTERS) and len(schema) == 2, 'unsupported candidate count')
    codes = dict(zip(names, LETTERS))
    passage = re.sub(r'\b[A-Z][a-z]+\b', lambda m: codes.get(m.group(), m.group()), text)
    lines = ['Extract facts. List matching letters or N for none.']
    lines += [f'{p}: {s} {v} {o}' for p, (s, v, o) in zip(PROPS, schema)]
    lines.append(passage)
    questions = ['\nRelations present:']
    for p in PROPS:
        questions.append(f'\nSubjects of {p}:')
        questions += [f'\n{p} from {a} to:' for a in codes.values()]
    return '\n'.join(lines), questions


def nodes(text):
    """Output column zero is N. Each candidate is a prefix of a directed triple."""
    names = mentions(text)
    yield 'R', {i+1: (i,) for i in range(2)}
    for i in range(2):
        yield 'H', {j+3: (i, a) for j, a in enumerate(names)}
        for a in names:
            yield 'F', {j+3: (i, a, b) for j, b in enumerate(names) if a != b}


def gold(row):
    return {(p, a, b) for a, p, b in row['facts']}


def decode(text, margins, cuts):
    selected = {()}
    for (stage, options), scores in zip(nodes(text), margins, strict=True):
        for col, key in options.items():
            if key[:-1] in selected and scores[col] > cuts[stage]:
                selected.add(key)
    return {k for k in selected if len(k) == 3}
