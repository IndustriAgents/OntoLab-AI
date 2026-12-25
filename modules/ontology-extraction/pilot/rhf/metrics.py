"""Directed exact scoring, validation calibration and family uncertainty."""
from collections import defaultdict
import itertools

import numpy as np

from data import mentions
from task import decode, gold, nodes


def rates(tp, fp, fn):
    return dict(tp=int(tp), fp=int(fp), fn=int(fn),
                precision=float(tp / (tp + fp)) if tp + fp else 0.,
                recall=float(tp / (tp + fn)) if tp + fn else 0.,
                f1=float(2 * tp / (2 * tp + fp + fn)) if 2*tp + fp + fn else None)


def evaluate(rows, scores, cuts):
    families = defaultdict(lambda: np.zeros(3, dtype=int))
    stages = defaultdict(lambda: np.zeros(3, dtype=int))
    result = []
    eligible = 0
    for row, matrix in zip(rows, scores, strict=True):
        truth = gold(row)
        names = mentions(row['text'])
        eligible += sum(s in names and o in names for _, s, o in truth)
        preds = decode(row['text'], matrix, cuts)
        families[row['family']] += (len(preds & truth),len(preds - truth),len(truth - preds))
        for stage, length in zip('RHF', (1, 2, 3)):
            # Local decisions ignore upstream gates. Full end-to-end metrics above do not.
            local = {key for (s, keys), values in zip(nodes(row['text']), matrix)
                     if s == stage for col,key in keys.items() if values[col] > cuts[s]}
            target = {k[:length] for k in truth}
            stages[stage] += (len(local & target), len(local-target), len(target-local))
        result.append(dict(id=row['id'], facts=[[s,p,o] for p,s,o in sorted(preds)],
                           exact=truth == preds, empty=not truth))
    summary = rates(*sum(families.values()))
    summary['families'] = {k:rates(*v) for k,v in families.items()}
    summary['local'] = {k:rates(*v) for k,v in stages.items()}
    macro = [x['f1'] for x in summary['families'].values() if x['f1'] is not None]
    summary.update(macro=float(np.mean(macro)) if macro else None, defined=len(macro),
                   eligible=eligible, exact=sum(x['exact'] for x in result),
                   empty=sum(x['empty'] for x in result),
                   correct_empty=sum(x['empty'] and x['exact'] for x in result))
    return summary, result


def calibrate(rows, scores, limits=None):
    """Exact grid search on validation. Include zero and the fully open gate."""
    paths, labels = [], []
    total = sum(len(gold(r)) for r in rows)
    for row, matrix in zip(rows, scores, strict=True):
        margins = {key:vals[col] for (_,keys), vals in zip(nodes(row['text']),matrix,strict=True)
                   for col,key in keys.items()}
        for key in margins:
            if len(key) == 3:
                paths.append([margins[key[:i]] for i in [1,2,3]])
                labels.append(key in gold(row))
    values = np.array(paths)
    grids = [sorted(set([0.,-1000.] + np.quantile(v, np.arange(.05,1,.05)).tolist()), key=abs)
             for v in values.T]
    if limits is not None:
        grids = [[v for v in grid if limits[s][0] <= v <= limits[s][1]]
                 for s,grid in zip("RHF",grids)]
    gates = [values[:,i,None] > grid for i,grid in enumerate(grids)]
    # For each R and H threshold compute scores at all F cutoffs.
    best, choice = -1., None
    y = np.array(labels)
    for i, j in itertools.product(range(len(grids[0])), range(len(grids[1]))):
        allow = gates[0][:,i] & gates[1][:,j]
        pred = gates[2][allow]
        f1 = 2 * pred[y[allow]].sum(0) / (pred.sum(0)+total)
        k = int(f1.argmax())
        if f1[k] > best:
            best = f1[k]
            choice = dict(R=grids[0][i], H=grids[1][j], F=grids[2][k])
    return choice


def paired(a,b):
    """b minus a. Resample whole families jointly."""
    names = sorted(a['families'])
    if names != sorted(b['families']):
        raise ValueError('incompatible families')
    idx = np.random.default_rng(42).integers(len(names),size=(10000,len(names)))

    def sampled(x):
        counts = np.array([[x['families'][k][col] for col in ['tp','fp','fn']] for k in names])
        tp, fp, fn = counts[idx].sum(1).T
        return 2*tp / (2*tp+fp+fn)

    return dict(delta=b['f1']-a['f1'], ci95=np.quantile(sampled(b)-sampled(a),[.025,.975]).tolist())
