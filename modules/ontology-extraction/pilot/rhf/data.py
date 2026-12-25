"""Private, synthetic-only RHF experiment. No benchmark or pilot inputs to generation."""
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

PROPS = 'XY'
LETTERS = 'ABCD'
# Last four families are validation only.
DEV = [
    ['bookbinding', 'binding', 'page', ['holds', 'held', 'secured', 'was held by'],
     ['creases', 'creased', 'wrinkled', 'was creased by']],
    ['holography', 'beam', 'hologram', ['illuminates', 'lit', 'illuminated', 'was illuminated by'],
     ['erases', 'erased', 'wiped out', 'was erased by']],
    ['printmaking', 'printing block', 'stencil', ['touches', 'touched', 'made contact with', 'was touched by'],
     ['predates', 'predated', 'formed before', 'formed after']],
    ['roasting', 'kiln', 'batch', ['dries', 'dried', 'removed moisture from', 'was dried by'],
     ['chars', 'charred', 'scorched', 'was charred by']],
]


def read(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def digest(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def write(path, rows):
    with Path(path).open('x') as out:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=out)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def mentions(text):
    """Propose every non-sentence-initial capitalized word. Does not read labels."""
    result = []
    for m in re.finditer(r'\b[A-Z][a-z]{3,10}\b', text):
        if text[:m.start()].rstrip()[-1:] not in '.!?':
            result.append(m.group())
    return list(dict.fromkeys(result))


def swap(row):
    return dict(row, schema=row['schema'][::-1],
                facts=[[s, 1-p, o] for s, p, o in row['facts']])


def generate(lexicon, count, seed):
    rand = random.Random(seed)
    used = set()

    def name():
        while True:
            s = ''.join(rand.choice(pool) for pool in
                        ('BCDFGHJKLMNPRSTVZ', 'aeiou', 'lnrs', 'bdgklmntv', 'aeiou', 'lnrs'))
            if count == 10:
                s += 'a'
            else:
                s += 'on'
            if s not in used:
                used.add(s)
                return s

    for family, domain, target, *pred in lexicon:
        schema = [[domain, p[0], target] for p in pred]
        for j in range(count):
            a, b, c, d = [name() for _ in range(4)]
            p = rand.randrange(2)
            # Each clause is (head, property, tail, asserted). Mix cardinality and direction.
            plans = [
                [(a,p,c,0), (b,1-p,c,0)],
                [(a,p,c,1), (a,p,d,0)],
                [(a,p,c,1), (b,p,c,0)],
                [(a,p,c,1), (b,1-p,d,0)],
                [(a,p,c,1), (a,1-p,d,1)],
                [(a,p,c,1), (b,p,d,1)],
                [(a,p,c,1), (b,p,c,1)],
                [(a,p,c,1), (a,p,d,1), (b,1-p,d,0)],
                [(a,p,c,1), (b,1-p,d,1), (b,p,c,1)],
                [(a,p,c,1), (b,1-p,c,0), (a,1-p,c,1)],
            ]
            plan = plans[j % len(plans)]
            rand.shuffle(plan)
            clauses, facts = [], []
            for s, k, o, yes in plan:
                v = rand.randrange(1, 4)
                left, right = f'the {domain} {s}', f'the {target} {o}'
                if v == 3:
                    left, right = right, left
                phrase = f'{left} {pred[k][v]} {right}'
                if yes:
                    facts.append([s, k, o])
                    lead = rand.choice(['', 'We found that ', 'Records show that ', 'Here ',
                                        'In this case ', 'As expected, ', 'Measurements confirm that '])
                else:
                    lead = rand.choice(['We ruled out the claim that ', 'It is false that ',
                                        'No data suggest that ', 'The report denied that ',
                                        'It remains unknown whether ', 'It is a myth that '])
                clause = lead + phrase
                clauses.append(clause[0].upper() + clause[1:] + '.')
            item = dict(id=f'{family}-{j:02d}', family=family, schema=schema,
                        text=' '.join(clauses), facts=facts)
            yield swap(item) if rand.getrandbits(1) else item


def check(rows):
    require(len({x['id'] for x in rows}) == len(rows), 'duplicate ID')
    require(len({x['text'].casefold() for x in rows}) == len(rows), 'duplicate text')
    for row in rows:
        names = mentions(row['text'])
        require(3 <= len(names) <= 4, (row['id'], names))
        require(len(row['schema']) == 2 and all(len(p) == 3 for p in row['schema']), 'bad schema')
        require(len(set(map(tuple, row['facts']))) == len(row['facts']), 'duplicate fact')
        for s, p, o in row['facts']:
            require(s in names and o in names and s != o and p in (0, 1), row['id'])


def prepare(folder):
    train = list(generate(json.loads((folder/'lexicon.json').read_text()), 20, 851))
    dev = list(generate(DEV, 10, 978))
    test = []
    for author in ['astra', 'fable']:
        for j, row in enumerate(read(folder / (author+'.jsonl'))):
            test.append(dict(row, id=f'{author}-{j:02d}'))
    check(train + dev + test)
    seen, entities = set(), set()
    for split, rows, size, groups in [('train',train,20,25), ('dev',dev,10,4), ('test',test,6,8)]:
        counts = Counter(x['family'] for x in rows)
        require(len(counts) == groups and set(counts.values()) == {size}, counts)
        require(not seen.intersection(counts), 'shared ontology family')
        seen.update(counts)
        names = {m for x in rows for m in mentions(x['text'])}
        require(not names.intersection(entities), names.intersection(entities))
        entities.update(names)
    for split, rows in [('train',train), ('dev',dev), ('test',test)]:
        write(folder / (split+'.jsonl'), rows)


if __name__ == '__main__':
    import sys
    prepare(Path(sys.argv[1]))
