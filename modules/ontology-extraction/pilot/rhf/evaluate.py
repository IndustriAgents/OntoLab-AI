"""One held-out evaluation per trained model. Predictions never condition on gold."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from audit import Screen
from backend import Backend
from cache import extract
from data import digest, read, require, swap, write
from fit import Batch, Projection, ZERO, predict
from metrics import evaluate, paired
from natural import multiword


def view(rows, mode):
    if mode=='multiword':
        return list(zip(*(multiword(row) for row in rows)))
    return ([swap(row) for row in rows] if mode=='swap' else rows), [{} for _ in rows]


def cache_test(root, b, mode, rows):
    folder = root/mode
    folder.mkdir(exist_ok=True)
    sha = digest(root.parent/('test.jsonl' if mode in ('test','swap') else 'natural.jsonl'))
    signature = dict(input=sha, code=digest(Path(__file__).with_name('natural.py')))
    lock = folder/'signature.json'
    if lock.exists():
        require(json.loads(lock.read_text())==signature,'test cache changed')
    else:
        lock.write_text(json.dumps(signature))
    for j,row in enumerate(rows):
        dest = folder/(row['id']+'.npz')
        require(dest.parent==folder,'invalid ID')
        if not dest.exists():
            z,h,scores,n = extract(b,row)
            require(np.isfinite(scores).all(),'invalid scores')
            np.savez(folder/'part.npz',z=z,h=h,scores=scores,tokens=n)
            (folder/'part.npz').replace(dest)
        if j%10==0:
            print(mode,j+1,flush=True)
    return Batch(rows,folder)


def score(root, folder, batch, aliases, proj, methods):
    results, outputs = {}, {}
    for arm,info in methods.items():
        scores = predict(batch,proj,root/'fit'/arm,arm)
        for key,cuts in [(arm,info['cuts']), (arm+'_raw',ZERO)]:
            summary, preds = evaluate(batch.rows,scores,cuts)
            for record,names in zip(preds,aliases,strict=True):
                record['facts'] = [[names.get(s,s),p,names.get(o,o)] for s,p,o in record['facts']]
            write(folder/(key+'.jsonl'),preds)
            results[key] = summary
            outputs[key] = preds
    return results,outputs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('model',type=Path)
    parser.add_argument('bridge',type=Path)
    parser.add_argument('--threads',type=int,default=8)
    args = parser.parse_args()
    root = args.root
    os.umask(0o077)
    torch.set_num_threads(1)
    proj = Projection(root)
    lock = root/'fit/lock.json'
    info = json.loads(lock.read_text())
    require(info['model']==proj.meta['model']==digest(args.model),'wrong model')
    for f,sha in proj.meta['code'].items():
        require(digest(Path(__file__).with_name(f))==sha,'cache code changed')
    for arm, settings in info['methods'].items():
        for artifact,sha in settings['artifacts'].items():
            require(digest(root/'fit'/arm/artifact)==sha,'changed checkpoint')
    audit = root.parent/'audit.json'
    require(digest(audit)==info['audit'],'audit changed')
    test = root.parent/'test.jsonl'
    require(digest(test)==json.loads(audit.read_text())['screened']['1-test.jsonl']['sha256'],
            'test not registered')
    natural = root.parent/'natural.jsonl'
    extra = Screen(read(root.parent/'train.jsonl')).scan(natural)
    b = Backend(args.model,args.bridge,args.threads)
    panels = {}
    for mode in ('test','swap','natural','multiword'):
        group,aliases = view(read(test if mode in ('test','swap') else natural),mode)
        panels[mode] = cache_test(root,b,mode,group),aliases
    b.close()
    out = root/'evaluation'
    out.mkdir()
    report = dict(lock=digest(lock),natural_audit=extra,results={},paired={},schema_pairs={})
    predictions = {}
    for mode,(batch,aliases) in panels.items():
        (out/mode).mkdir()
        table,preds = score(root,out/mode,batch,aliases,proj,info['methods'])
        report['results'][mode] = table
        predictions[mode] = preds
        report['paired'][mode] = paired(table['base'],table['lora'])
        print(mode,[(k,round(v['f1'],3)) for k,v in table.items()],flush=True)
    for arm,preds in predictions['test'].items():
        other = predictions['swap'][arm]
        pairs = list(zip(preds,other,strict=True))
        require(all(a['id']==b['id'] for a,b in pairs),'misaligned schemas')
        report['schema_pairs'][arm] = dict(
            both=sum(a['exact'] and b['exact'] for a,b in pairs),
            both_nonempty=sum(a['exact'] and b['exact'] and not a['empty'] for a,b in pairs),
            consistent=sum({(s,1-p,o) for s,p,o in a['facts']}==set(map(tuple,b['facts']))
                           for a,b in pairs))
    (out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__ == '__main__':
    main()
