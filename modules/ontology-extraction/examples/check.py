"""Check the illustrative examples, including exact evidence offsets and stage labels."""
import json
from pathlib import Path
root = Path(__file__).parent
schema = json.loads((root/'schema.json').read_text())
records = [json.loads(line) for line in (root/'passages.jsonl').read_text().splitlines()]
assert len(records) == len({x['id'] for x in records})
for row in records:
    text = row['text']
    mentions = row['mentions']
    assert row['schema'] == schema['id']
    for key, m in mentions.items():
        assert 0 <= m['start'] < m['end'] <= len(text)
        assert text[m['start']:m['end']] == m['label']
    heads = set()
    for f in row['facts']:
        p = schema['properties'][f['property']]
        h = mentions[f['subject']]
        assert h['type'] == p['domain']
        assert ('object' in f) != ('literal' in f)
        if 'object' in f:
            v = mentions[f['object']]
            assert v['type'] == p['range']
            value = v['label']
        else:
            assert f['literal']['datatype'] == p['range']
            value = f['literal']['raw']
        a,b = f['evidence']
        assert 0 <= a < b <= len(text)
        assert value in text[a:b] and h['label'] in text[a:b]
        heads.add((f['property'], f['subject']))
    assert sorted({p for p,h in heads}) == row['select']
    assert sorted(heads) == [tuple(v) for v in row['heads']]
    assert row['scope'] == 'complete'
print('Verified', len(records), 'fictional examples. This checks structure, not truth.')
