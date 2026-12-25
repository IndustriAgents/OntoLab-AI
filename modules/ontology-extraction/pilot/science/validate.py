"""Cross-check exported rows, reference screens and linked targets offline."""
from collections import Counter
import json
from pathlib import Path
import sys
import itertools

from exclusions import lines, check, sha, normalized
from choose import ngrams


def verify(root, corpus=None):
    corpus = corpus or root
    screen=corpus/'screen'
    registry=json.loads((screen/'registry.json').read_text())
    check(registry['reference']==sha(screen/'reference.txt'),'corrupt reference')
    summary=json.loads((root/'summary.json').read_text())
    for name,value in summary['sha256'].items():
        check(sha(root/name)==value,'checksum '+name)
    rows=list(lines(root/'train.jsonl'))
    sources=list(lines(root/'provenance.jsonl'))
    val=list(lines(corpus/'validation-reserved.jsonl'))
    test=list(lines(corpus/'test-reserved.jsonl'))
    check((len(rows),len(sources),len(val),len(test))==(500,500,75,96),'wrong counts')
    all_rows=sources+val+test
    for field in ('source','pmcid','title','text','id'):
        check(len({normalized(x[field]) if field in ('title','text') else x[field] for x in all_rows})
              ==len(all_rows),'duplicate '+field)
    for left,right in itertools.combinations([rows,val,test],2):
        check({x['family'] for x in left}.isdisjoint(x['family'] for x in right),'family leak')
    refs={}
    for pool,report in [('pool','matches'),('reserve-pool','reserve-matches')]:
        for row,line,normal in zip(lines(screen/(pool+'.jsonl')),
                                   (screen/report).read_text().splitlines(),
                                   (screen/(pool+'.txt')).read_text().splitlines(),strict=True):
            check(normalized(row['text'])==normal,'screen input')
            flags,peak=line.split()
            refs[(row['source'],row['text'])]=(int(flags),float(peak))
    seen=set()
    all_grams=[]
    maximum=0
    peak_within=0
    for x in all_rows:
        key=(x['source'],x['text'])
        flags,peak=refs[key]
        check(not flags and peak<.6 and peak==x['max_overlap'],'reference overlap')
        check(x['source'] not in registry['ids'] and normalized(x['title']) not in registry['titles'],
              'reserved work')
        check(x['license'] in ('cc by','cc0') and x['pmcid'] and x['authors'],'source metadata')
        check(x['abstract'][x['start']:x['end']]==x['text'],'source coordinates')
        maximum=max(maximum,peak)
        window=ngrams(x['text'],8)
        check(seen.isdisjoint(window),'shared eight-word phrase')
        seen.update(window)
        text=normalized(x['text'])
        grams={text[i:i+5] for i in range(len(text)-4)}
        for prev in all_grams:
            peak_within=max(peak_within,len(prev&grams)/min(len(prev),len(grams)))
        all_grams.append(grams)
    check(peak_within<.6,'near duplicate')
    grouped={x['id']:[] for x in rows}
    for t in lines(root/'targets.jsonl'):
        grouped[t['id']].append(t)
    boundaries=[]
    for row,src in zip(rows,sources,strict=True):
        check(all(row[k]==src[k] for k in ('id','source','text','schema','family')),'provenance mismatch')
        check(row['split']=='train' and row['human_reviewed'] is False,'label source')
        truth=set()
        for f in row['facts']:
            truth.add((f['s'],f['p'],f['o']))
            offsets=f['offsets']
            left,right=offsets['window']
            check(row['text'][left:right]==f['e'],'quote')
            for field,end in [('subject','s'),('object','o')]:
                i,j=offsets[field]
                text=row['text']
                check(left<=i<j<=right and text[i:j]==f[end],'surface')
                if (i and text[i-1].isalnum() and text[i].isalnum()) or (
                        j<len(text) and text[j-1].isalnum() and text[j].isalnum()):
                    boundaries.append(row['id'])
        group=grouped[row['id']]
        rel=[t for t in group if t['stage']=='R']
        heads=[t for t in group if t['stage']=='H']
        facts=[t for t in group if t['stage']=='F']
        check(len(rel)==1 and set(rel[0]['answer'])=={p for s,p,o in truth},'R mismatch')
        check({t['property'] for t in heads}==set(row['schema']),'missing H')
        check({(s,t['property']) for t in heads for s in t['answer']}==
              {(s,p) for s,p,o in truth},'H mismatch')
        check({(t['subject'],t['property'],o) for t in facts for o in t['answer']}==truth,'F mismatch')
    counts={k:sum(v['rows'] for n,v in registry['sources'].items() if n.startswith('pilot')==pilot)
            for k,pilot in [('benchmark_records',False),('prior_records',True)]}
    result=dict(**counts,verified_rows=len(all_rows),max_reference_overlap=maximum,
                max_internal_overlap=peak_within,partial_word_flags=sorted(set(boundaries)))
    (root/'verification.json').write_text(json.dumps(result,indent=2))
    print(result)


if __name__=='__main__':
    verify(*map(Path,sys.argv[1:]))
