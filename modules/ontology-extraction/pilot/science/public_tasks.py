"""Reconstruct selected passages exclusively from the open API records, stripping metadata."""
import json
from pathlib import Path
import sys
from exclusions import check
from prepare import clean, passage
from schema import TOPICS


def tasks(public, selected):
    result={}
    for family, ids in selected.items():
        docs=json.loads((public/(family+'.json')).read_text())['docs']
        texts={}
        for doc in docs:
            doi=doc['id']
            if doi not in ids:
                continue
            abstract=clean(' '.join(doc['abstract']))
            i,j=passage(abstract,doi)
            texts[ids[doi]]=abstract[i:j]
        check(set(texts)==set(ids.values()),'missing material')
        result[family]=dict(properties=TOPICS[family],passages=texts)
    return result


if __name__=='__main__':
    folder=Path(sys.argv[1])
    batch=tasks(folder/'public',json.loads(sys.stdin.read()))
    (folder/'tasks.json').write_text(json.dumps(batch,ensure_ascii=False))
