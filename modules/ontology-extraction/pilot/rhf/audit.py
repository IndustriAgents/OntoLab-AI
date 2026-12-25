"""One-way exclusion screen. Reads text only from benchmarks, emits aggregate counts."""
import gzip
import json
import os
import re
import sys
import unicodedata
from collections import defaultdict, Counter
from pathlib import Path

import ijson

from data import digest, read, require, check, generate, DEV

FILES = ['train_annotated.json.gz','train_distant.json.gz','dev.json.gz','test.json.gz',
         'train_revised.json','dev_revised.json','test_revised.json']
PIN = 'ea673b7ef91e16510d7eb88863d3903e47318dc5653ef361266f27ae3b84723c'


def normalize(text):
    words = re.findall(r'\w+', unicodedata.normalize('NFKC', text).casefold())
    return re.sub(r'\d+', '0', ' '.join(words))


def grams(text, size=5):
    return {text[i:i+size] for i in range(max(1, len(text)-size+1))}


def documents(path):
    if path.suffix == '.jsonl':
        for row in read(path):
            yield row['text']
        return
    with (gzip.open if path.suffix == '.gz' else open)(path, 'rb') as f:
        for record in ijson.items(f, 'item'):
            yield ' '.join(' '.join(s) for s in record['sents'])


class Screen:
    def __init__(self, rows):
        self.index = defaultdict(list)
        self.lengths = []
        self.phrases = set()
        for i, row in enumerate(rows):
            text = normalize(row['text'])
            self.phrases.update(phrases(text))
            keys = grams(text)
            self.lengths.append(len(keys))
            for key in keys:
                self.index[key].append(i)

    def scan(self, path):
        largest = 0
        count = 0
        for line in documents(path):
            text = normalize(line)
            require(text and self.phrases.isdisjoint(phrases(text)), 'empty or 8-word overlap')
            keys = grams(text)
            hits = Counter(i for key in keys for i in self.index.get(key, ()))
            peak = max((n/min(len(keys), self.lengths[i]) for i,n in hits.items()), default=0.)
            require(peak < 0.6, 'possible duplicate')
            largest = max(peak, largest)
            count += 1
        require(count, 'empty exclusion file')
        return dict(rows=count, sha256=digest(path), max_overlap=largest)


def phrases(text):
    tokens = text.split()
    return (tuple(tokens[i:i+8]) for i in range(len(tokens)-7))


def main(root, pilots):
    os.umask(0o077)
    train, dev, test = [read(root/(s+'.jsonl')) for s in ('train','dev','test')]
    check(train+dev+test)
    lex = json.loads((root/'lexicon.json').read_text())
    require(train == list(generate(lex,20,851)) and len(train)==500, 'unexpected training source')
    require(dev == list(generate(DEV,10,978)), 'unexpected validation source')
    require(len(pilots)==3 and sum(len(read(p)) for p in pilots)==160, 'missing pilot rows')
    reserved = {normalize(r['family']) for f in pilots for r in read(f)}
    reserved.update(normalize(r['family']) for r in dev+test)
    require(reserved.isdisjoint(normalize(x['family']) for x in train), 'reserved family')
    require(digest(root/'exclude/test_revised.json')==PIN, 'incorrect Re-DocRED test')
    scan = Screen(train)
    out = {'train':digest(root/'train.jsonl'),'lexicon':digest(root/'lexicon.json'),'screened':{}}
    paths = [root/'dev.jsonl',root/'test.jsonl'] + pilots + [root/'exclude'/f for f in FILES]
    for i, path in enumerate(paths):
        name = f'{i}-{path.name}'
        out['screened'][name] = scan.scan(path)
        print(name,out['screened'][name],flush=True)
    with (root/'audit.json').open('x') as f:
        json.dump(out,f,indent=2)


if __name__ == '__main__':
    main(Path(sys.argv[1]), list(map(Path,sys.argv[2:])))
