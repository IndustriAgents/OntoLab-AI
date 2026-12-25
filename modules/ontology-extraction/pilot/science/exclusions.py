"""One-way exclusion registry. Never feed these rows to annotators or a trainer."""
import gzip
import hashlib
import json
import re
import sys
import unicodedata
from pathlib import Path


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def lines(path):
    with path.open() as f:
        yield from (json.loads(s) for s in f if s.strip())


def normalized(text):
    folded = unicodedata.normalize('NFKC',text).casefold()
    return re.sub(r'\d+', '0', ' '.join(re.findall(r'\w+',folded)))


def articles(path):
    import ijson
    with (gzip.open if path.suffix=='.gz' else open)(path,'rb') as f:
        for record in ijson.items(f,'item'):
            yield ' '.join(' '.join(s) for s in record['sents'])


def registry(old, pilots, dest):
    audit = json.loads((old/'audit.json').read_text())
    extra = json.loads((old/'supplement.json').read_text())
    counts, ids, titles = {}, set(), set()
    with (dest/'reference.txt').open('x') as out:
        def add(key, data, path, expected=None):
            checksum = sha(path)
            if expected:
                check(checksum==expected, 'changed source '+key)
            size = 0
            for value in data:
                s = normalized(value)
                if s:
                    print(s,file=out)
                ids.update(re.findall(r'10\.1371/journal\.[a-z]+\.\d+',value.lower()))
                size += 1
            counts[key] = dict(rows=size,sha256=checksum)

        for key, meta in audit['screened'].items():
            if int(key.split('-')[0])<5:
                continue
            path = old/'exclude'/key.split('-',1)[1]
            add(path.name,articles(path),path,meta['sha256'])
            check(counts[path.name]['rows']==meta['rows'],'count')
        for category, field in [('scier','sentence'),('text2kg','sent')]:
            for name,digest in extra[category]['hashes'].items():
                path = old/'exclude'/name
                add(name,(x[field] for x in lines(path)),path,digest)
        check(sum(x['rows'] for x in counts.values())==132243,'incomplete benchmarks')
        for path in list(pilots)+[old/(s+'.jsonl') for s in ('train','dev','test','natural','demo')]:
            rows = list(lines(path))
            ids.update(x['source'].lower() for x in rows if x.get('source','').startswith('10.'))
            add('pilot'+str(len(counts)),(x['text'] for x in rows),path)
            credits = path.parent/('articles/credits.json' if 'registry' in path.name else 'credits.json')
            if credits.is_file():
                recs=json.loads(credits.read_text())
                for x in recs if isinstance(recs,list) else recs['items']:
                    titles.add(normalized(x['title']))
    manifest=dict(sources=counts,reference=sha(dest/'reference.txt'),ids=sorted(ids),titles=sorted(titles))
    (dest/'registry.json').write_text(json.dumps(manifest,indent=2))
    print(sum(x['rows'] for x in counts.values()),len(ids),len(titles))


if __name__=='__main__':
    registry(Path(sys.argv[1]),list(map(Path,sys.argv[3:])),Path(sys.argv[2]))
