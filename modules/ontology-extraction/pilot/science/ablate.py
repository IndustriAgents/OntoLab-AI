"""Exploratory paired representation interventions on the retired natural diagnostic."""
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'rhf'))
from backend import Backend
from data import digest, read, require, mentions, LETTERS
from fit import Projection, load_adapter
from metrics import evaluate
from natural import multiword
from task import render,nodes


def intervention(row, mode):
    item, aliases=multiword(row)
    keys=mentions(item['text'])
    prompt,questions=render(item['text'], item['schema'])
    order=list(range(len(keys)))
    if mode=='reverse':
        order.reverse()
    if mode=='names':
        lookup={k:aliases[k]+' ['+LETTERS[i]+']' for i,k in enumerate(keys)}
        passage=re.sub(r'\b[A-Z][a-z]+\b',lambda m:lookup.get(m.group(),m.group()),item['text'])
        prompt=prompt.rsplit('\n',1)[0]+'\n'+passage
    elif mode=='reverse':
        table={LETTERS[i]:LETTERS[j] for i,j in enumerate(order)}
        def relabel(s):
            return re.sub(r'\b[A-D]\b',lambda m:table.get(m.group(),m.group()),s)
        # Rebuild from entity spans to leave any untagged article "A" alone.
        lookup={k:LETTERS[order[j]] for j,k in enumerate(keys)}
        passage=re.sub(r'\b[A-Z][a-z]+\b',lambda m:lookup.get(m.group(),m.group()),item['text'])
        prompt=prompt.rsplit('\n',1)[0]+'\n'+passage
        questions=[relabel(q) for q in questions]
    else:
        raise ValueError(mode)
    return item,prompt,questions,[0,1,2]+[3+i for i in order]+list(range(3+len(order),7))


def run(root,model,bridge,out):
    proj=Projection(root)
    require(digest(model)==proj.meta['model'],'model changed')
    methods=json.loads((root/'fit/lock.json').read_text())['methods']
    adapters={s:load_adapter(root/'fit/lora'/(s+'.gguf'),proj.meta) for s in 'RHF'}
    views=read(root.parent/'natural.jsonl')
    b=Backend(model,bridge,8)
    report={}
    for mode in ('names','reverse'):
        items=[]
        scores={'base':[],'lora':[]}
        for row in views:
            item,prompt,questions,cols=intervention(row,mode)
            z,h,_,_=b.forward(prompt,questions)
            z,h=torch.from_numpy(z),torch.from_numpy(h)
            scores['base'].append(proj(h)[:,cols].numpy())
            for i,(stage,_) in enumerate(nodes(item['text'])):
                a,w=adapters[stage]
                h[i]+=w @ (a @ z[i])
            scores['lora'].append(proj(h)[:,cols].numpy())
            items.append(item)
        report[mode]={}
        for arm,matrix in scores.items():
            summary,outputs=evaluate(items,matrix,methods[arm]['cuts'])
            prior=read(root/'evaluation/multiword'/(arm+'.jsonl'))
            changed=0
            for row,old,pred in zip(views,prior,outputs,strict=True):
                _,aliases=multiword(row)
                predicted={(aliases[s],p,aliases[o]) for s,p,o in pred['facts']}
                changed+=predicted!=set(map(tuple,old['facts']))
            report[mode][arm]=dict(summary=summary,changed=changed)
            print(mode,arm,summary['tp'],summary['fp'],summary['f1'],changed,flush=True)
        out.write_text(json.dumps(report,indent=2))
    b.close()


if __name__=='__main__':
    torch.set_num_threads(1)
    run(*map(Path,sys.argv[1:]))
