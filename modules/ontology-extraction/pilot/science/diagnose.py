"""Retrospective only. The twenty diagnostic sentences cannot supply deployment thresholds."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'rhf'))
from data import read
from task import nodes, gold
from natural import multiword
from fit import Projection, Batch, predict
from metrics import evaluate, rates


def rank(values):
    ordered = sorted(values, key=lambda x:-x[0])
    tp = total = ap = best = 0
    n = sum(v[1] for v in ordered)
    for i,(score,positive) in enumerate(ordered,1):
        tp += positive
        if positive:
            ap += tp/i
        if i==len(ordered) or score!=ordered[i][0]:
            best = max(best,2*tp/(n+i))
        total += 1
    return dict(ap=ap/n,best_same_set_f1=best,positives=n,count=total,
                positive_median=float(np.median([s for s,p in ordered if p])),
                negative_median=float(np.median([s for s,p in ordered if not p])))


def thresholds_by_family(facts):
    """Diagnostic leave-one-schema-out. No cutoff is exported or used for training."""
    pooled=[0,0,0]
    by_family={}
    for family,test in facts.items():
        others=[v for k,vs in facts.items() if k!=family for v in vs]
        order=sorted(others,reverse=True)
        correct=sum(y for _,y in order)
        hits=best=0
        cutoff=float('inf')
        for n,(s,y) in enumerate(order,1):
            hits+=y
            if n==len(order) or s!=order[n][0]:
                f1=2*hits/(n+correct)
                if f1>best:
                    best,cutoff=f1,s
        tp=sum(y for s,y in test if s>=cutoff)
        fp=sum(1-y for s,y in test if s>=cutoff)
        fn=sum(y for s,y in test if s<cutoff)
        by_family[family]=rates(tp,fp,fn)
        pooled=[a+b for a,b in zip(pooled,[tp,fp,fn])]
    return dict(pooled=rates(*pooled),by_family=by_family)


def replay(root):
    proj = Projection(root)
    info = json.loads((root/'fit/lock.json').read_text())
    rows = [multiword(r)[0] for r in read(root.parent/'natural.jsonl')]
    batch = Batch(rows,root/'multiword')
    out = {}
    for arm in ['base','lora','seed29','seed41','probe']:
        scores = predict(batch,proj,root/'fit'/arm,arm)
        cuts = info['methods'][arm]['cuts']
        summary,_ = evaluate(rows,scores,cuts)
        saved = json.loads((root/'evaluation/report.json').read_text())['results']['multiword'][arm]
        if summary != saved:
            raise ValueError('replay mismatch')
        local = {s:[] for s in 'RHF'}
        family_scores={}
        gates = {s:0 for s in 'RHF'}
        for row,vals in zip(rows,scores,strict=True):
            truth = gold(row)
            path = {}
            for (s,opts),v in zip(nodes(row['text']),vals,strict=True):
                for i,key in opts.items():
                    path[key]=float(v[i])
                    local[s].append((float(v[i]),int(any(k[:len(key)]==key for k in truth))))
            family_scores.setdefault(row['family'],[]).extend(
                (score,int(key in truth)) for key,score in path.items() if len(key)==3)
            for key in truth:
                for i,s in enumerate('RHF',1):
                    if path[key[:i]]<=cuts[s]:
                        break
                    gates[s]+=1
        out[arm] = dict(gold_surviving=gates,f_only_lofo=thresholds_by_family(family_scores),
                        f_only_original=summary['local']['F'],stages={s:rank(v) for s,v in local.items()},cuts=cuts,
                        tp=summary['tp'],fp=summary['fp'],fn=summary['fn'])
    return out


if __name__=='__main__':
    torch.set_num_threads(1)
    print(json.dumps({name:replay(Path(sys.argv[1])/name) for name in ['qwen','mistral']},indent=2))
