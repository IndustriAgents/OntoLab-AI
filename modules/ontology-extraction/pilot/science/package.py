"""Export machine references, evidence windows, audit trail and linked RHF targets."""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from exclusions import check, lines, sha
from prepare import dump


def surface_offsets(text, surface):
    check(surface and surface.strip()==surface, 'empty or untrimmed endpoint')
    return [(x.start(),x.end()) for x in re.finditer(re.escape(surface),text)
            if not (x.start() and text[x.start()-1].isalnum() and surface[0].isalnum())
            and not (x.end()<len(text) and text[x.end()].isalnum() and surface[-1].isalnum())]


def evidence(text, subject, obj):
    """Shortest complete sentence window containing a pair, with Unicode character offsets."""
    cuts = [0]+[m.end() for m in re.finditer(r'(?<=[.!?]) +(?=[A-Z(\d])',text)]+[len(text)]
    options=[]
    for a,b in surface_offsets(text,subject):
        for c,d in surface_offsets(text,obj):
            if a<d and c<b:
                continue
            left=max(x for x in cuts if x<=min(a,c))
            right=min(x for x in cuts if x>=max(b,d))
            while text[right-1].isspace():
                right-=1
            if sum(left < cut < right for cut in cuts)>1:
                continue
            options.append((right-left,max(b,d)-min(a,c),a,b,c,d,left,right))
    check(options,'missing, overlapping or distant endpoints')
    _,_,a,b,c,d,i,j=min(options)
    return dict(subject=[a,b],object=[c,d],window=[i,j],quote=text[i:j],
                alternatives=len(options))


def grounded(row, triples):
    check(isinstance(triples,list),'unresolved label')
    result=[]
    for s,k,o in triples:
        p=f'p{k}'
        check(type(k)==int and p in row['schema'] and s!=o,'bad predicate or self link')
        loc=evidence(row['text'],s,o)
        result.append(dict(s=s,p=p,o=o,e=loc['quote'],offsets={k:v for k,v in loc.items() if k!='quote'}))
    check(len({(v['s'],v['p'],v['o']) for v in result})==len(result),'duplicate')
    return result


def targets(item):
    """Link by item ID. No text from evaluation, generated aliases or gold candidate lists."""
    links=defaultdict(lambda:defaultdict(set))
    for f in item['facts']:
        links[f['p']][f['s']].add(f['o'])
    yield dict(id=item['id'],stage='R',answer=sorted(links))
    for p in item['schema']:
        yield dict(id=item['id'],stage='H',property=p,answer=sorted(links[p]))
        for s,objects in links[p].items():
            yield dict(id=item['id'],stage='F',property=p,subject=s,answer=sorted(objects))


def load_batches(folder):
    labels={}
    for path in sorted(folder.glob('*.json')):
        data=json.loads(path.read_text())
        check(labels.keys().isdisjoint(data),'duplicate label IDs')
        labels.update(data)
    return labels


def resolve(root, votes, source_name, prefix, write):
    a,b,decisions=[load_batches(votes/name) for name in
                   ('claude-opus-5-6','claude-fable-5-2','decisions')]
    queue=set()
    for path in (votes/'queues').glob('*.json'):
        queue.update(json.loads(path.read_text())['review'])
    sources=list(lines(root/source_name))
    public=json.loads((votes/'tasks.json').read_text())
    usable=[]; rejected=[]; missing=[]
    for i,src in enumerate(sources):
        key=f'{prefix}{i:03}'
        group=public[src['family']]
        check(group['passages'][key]==src['text'],'annotation text mismatch')
        check(group['properties']==['|'.join([v['domain'],v['definition'],v['range']])
              for v in src['schema'].values()],'annotation schema mismatch')
        if key not in a or key not in b:
            missing.append(key)
            continue
        def tuples(v):
            return {tuple(f) for f in (v or [])}
        first,second=tuples(a[key]),tuples(b[key])
        agree=first==second and a[key] is not None and b[key] is not None
        if not agree or key in queue:
            if key not in decisions:
                missing.append(key)
                continue
            final=decisions[key]
            method='astra-audit' if agree else 'astra-disagreement'
        else:
            final=a[key]
            method='agreement'
        vote=dict(id=src['id'],key=key,opus=a[key],fable=b[key],review=method,
                  astra=decisions.get(key),changed_agreement=agree and tuples(final)!=first)
        try:
            facts=grounded(src,final)
        except (ValueError,TypeError) as e:
            rejected.append(dict(vote,reason=str(e),family=src['family']))
            continue
        check(src['text']==src['abstract'][src['start']:src['end']],'source offset mismatch')
        item={k:src[k] for k in ('id','source','text','family','schema')}
        item.update(split='train',label_source=method,human_reviewed=False,facts=facts)
        usable.append((src,item,vote))
    print(source_name,'usable',len(usable),'pending',len(missing),'decisions',len(decisions),
          'rejected',[(x['key'],x['reason']) for x in rejected])
    if write:
        check(not missing and set(a)==set(b)=={f'{prefix}{i:03}' for i in range(len(sources))}
              and queue==set(decisions),'incomplete labels')
    return usable,rejected


def pack(root, votes, write=False):
    selected,invalid=resolve(root,votes,'sources.jsonl','x',write)
    spare,invalid_spare=resolve(root,votes/'reserve-annotations','spare.jsonl','b',write)
    if not write:
        return
    # Prefer the same family. Break ties by the frozen order, without inspecting target counts.
    for rejected in invalid:
        check(spare,'no spare documents')
        idx=next((i for i,(src,_,_) in enumerate(spare) if src['family']==rejected['family']),0)
        replacement=spare.pop(idx)
        rejected['replaced_by']=replacement[0]['id']
        selected.append(replacement)
    sources,out,audit=map(list,zip(*selected))
    check(len(sources)==len(out)==len({r['id'] for r in out})==len({r['source'] for r in out})==500,
          'need 500 resolved distinct sources')
    counts=Counter()
    for record in audit:
        first,second=[{tuple(x) for x in record[k] or []} for k in ('opus','fable')]
        agree=first==second and record['opus'] is not None and record['fable'] is not None
        counts.update(dict(shared=len(first&second),opus=len(first),fable=len(second),
                           exact=int(agree),both_empty=int(agree and not first)))
    dump(root/'rejected.jsonl',invalid+invalid_spare)
    dump(root/'provenance.jsonl',sources)
    facts=[f for r in out for f in r['facts']]
    linked=[t for r in out for t in targets(r)]
    stages=Counter(t['stage'] for t in linked)
    check(sum(len(t['answer']) for t in linked if t['stage']=='F')==len(facts),'lost tail')
    summary=dict(passages=len(out),facts=len(facts),stages=stages,decisions=sum(x['review']!='agreement' for x in audit),replaced=len(invalid),
        exact_agreements=counts['exact'],agreement=counts,
        triple_f1=2*counts['shared']/(counts['opus']+counts['fable']),
        median_words=median(len(r['text'].split()) for r in out),
        empty=sum(not r['facts'] for r in out),multi_fact=sum(len(r['facts'])>1 for r in out),
        multi_property=sum(len({f['p'] for f in r['facts']})>1 for r in out),
        multiword_pairs=sum(' ' in f['s'] or ' ' in f['o'] for f in facts),
        audited_agreements=sum(x['review']=='astra-audit' for x in audit),
        changed_agreements=sum(x['changed_agreement'] for x in audit),
        repeat_spans=sum(f['offsets']['alternatives']>1 for f in facts),
        license_counts=Counter(x['license'] for x in sources),
        schema_sizes=Counter(len(x['schema']) for x in out),families={})
    for family in sorted({x['family'] for x in out}):
        rows=[x for x in out if x['family']==family]
        summary['families'][family]=dict(passages=len(rows),facts=sum(len(x['facts']) for x in rows),
            empty=sum(not x['facts'] for x in rows),properties=len(rows[0]['schema']))
    dump(root/'train.jsonl',out)
    dump(root/'targets.jsonl',linked)
    dump(root/'votes.jsonl',audit)
    dump(root/'review.jsonl',[{k:x[k] for k in ['id','source','text','schema']} for x in out])
    summary['sha256']={name:sha(root/name) for name in ['train.jsonl','targets.jsonl','provenance.jsonl','votes.jsonl']}
    (root/'summary.json').write_text(json.dumps(summary,indent=2))


if __name__=='__main__':
    pack(Path(sys.argv[1]), Path(sys.argv[2]), '--write' in sys.argv)
