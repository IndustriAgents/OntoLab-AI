"""Exploratory active-gate sensitivity analysis, added after seeing validation choices."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from data import digest, read, require, write
from fit import Batch, Projection, inputs, predict
from metrics import calibrate, evaluate, paired
from task import nodes


def gate_limits(rows, scores):
    values = {s:[] for s in 'RHF'}
    for row, matrix in zip(rows,scores,strict=True):
        for (stage,opts),v in zip(nodes(row['text']),matrix,strict=True):
            values[stage].extend(float(v[k]) for k in opts)
    return {s:np.quantile(v,[.10,.90]).tolist() for s,v in values.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action',choices=['lock','score'])
    parser.add_argument('root',type=Path)
    args = parser.parse_args()
    root = args.root
    os.umask(0o077)
    torch.set_num_threads(1)
    proj = Projection(root)
    lock = root/'fit/lock.json'
    fixed = root/'active-lock.json'
    primary = json.loads(lock.read_text())
    arms = ('base','lora','seed29','seed41')
    if args.action=='lock':
        dev = inputs(root,'dev')
        info = dict(primary=digest(lock),methods={})
        for arm in arms:
            scores = predict(dev,proj,root/'fit'/arm,arm)
            limits = gate_limits(dev.rows,scores)
            cuts = calibrate(dev.rows,scores,limits)
            info['methods'][arm] = dict(cuts=cuts,limits=limits,
                validation=evaluate(dev.rows,scores,cuts)[0]['f1'])
        with fixed.open('x') as out:
            json.dump(info,out,indent=2)
        return
    info = json.loads(fixed.read_text())
    require(info['primary']==digest(lock), 'primary changed')
    report = json.loads((root/'evaluation/report.json').read_text())
    require(report['lock']==info['primary'], 'report mismatch')
    test = Batch(read(root.parent/'test.jsonl'),root/'test')
    results = {}
    out = root/'active'
    out.mkdir()
    for arm in arms:
        scores = predict(test,proj,root/'fit'/arm,arm)
        cuts = info['methods'][arm]['cuts']
        summary,preds = evaluate(test.rows,scores,cuts)
        write(out/(arm+'.jsonl'),preds)
        results[arm] = summary
        # Show whether each original stage actually removes any competing fact.
        original = primary['methods'][arm]['cuts']
        removal = {}
        for stage in 'RHF':
            relaxed = dict(original)
            relaxed[stage] = -1000.
            alt,_ = evaluate(test.rows,scores,relaxed)
            ref = report['results']['test'][arm]
            removal[stage] = dict(suppressed_true=alt['tp']-ref['tp'],
                                  suppressed_false=alt['fp']-ref['fp'])
        results[arm]['primary_gate_effects'] = removal
    results['paired'] = paired(results['base'],results['lora'])
    (out/'report.json').write_text(json.dumps(results,indent=2,allow_nan=False))


if __name__ == '__main__':
    main()
