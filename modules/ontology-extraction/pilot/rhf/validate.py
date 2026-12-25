"""Numerical audit on validation only. Verify each GGUF in a live llama.cpp context."""
import argparse
import ctypes as c
import json
import os
from pathlib import Path

import gguf
import numpy as np
import torch

from backend import Backend
from data import digest, read, require
from fit import Projection, load_adapter
from task import render


def audit(root, model, lib, threads, row, adapters):
    proj = Projection(root)
    meta = proj.meta
    require(digest(model)==meta['model'], 'model mismatch')
    b = Backend(model, lib, threads)
    gg = gguf.GGUFReader(model)
    tensors = {t.name:t for t in gg.tensors}
    output = tensors['output.weight']
    require(output.tensor_type==gguf.GGMLQuantizationType.Q6_K,'unsupported head')
    weights = np.ascontiguousarray(output.data[b.ids])
    native = c.CDLL(os.fspath(lib.with_name('restrict.so')))
    native.restrict_q6.argtypes = [c.c_int,c.c_int,c.c_int,c.c_void_p,c.c_void_p,c.c_void_p]
    native.restrict_q6.restype = None

    def restricted(states):
        x = proj.normalized(torch.tensor(states)).contiguous().numpy()
        logits = np.zeros((len(states),len(b.ids)),dtype='f')
        native.restrict_q6(len(states), x.shape[1], len(b.ids), weights.ctypes.data,
                           x.ctypes.data, logits.ctypes.data)
        return logits

    def err(a,b):
        return float(np.max(np.abs(a-b)))

    prompt, questions = render(row['text'],row['schema'])
    z,h,scores,_ = b.forward(prompt,questions)
    check = {'true_native_vs_restricted_max':err(scores,restricted(h)),
             'true_native_vs_fp32_max':err(scores,proj.logits(torch.tensor(h)).numpy())}
    check['prefix'] = {}
    for stage,index in [('R',0),('H',1),('F',2)]:
        question = questions[index]
        one = b.forward(prompt,[question])
        diff = err(one[2][0],scores[index])
        text = prompt + (' ' if b.arch=='llama' else '') + question
        ids = np.concatenate((b.encode(prompt,True),b.encode(question)))
        canonical = np.array_equal(ids,b.encode(text,True))
        for token,char in zip(b.ids,'NXYABCD'):
            require(np.array_equal(np.append(b.encode(question),token),b.encode(question+' '+char)),
                    'verbalizer tokenization mismatch')
        check['prefix'][stage] = dict(canonical=canonical, logit_max=diff, z_max=err(one[0][0],z[index]))
    # Changing batch size can change quantized kernels. Mutate the other branches
    # at fixed shape, keeping the first R, H and F queries exactly intact.
    mutated = questions[:3]+[q.translate(str.maketrans('XYAB','YXBA')) for q in questions[3:]]
    require([len(b.encode(q)) for q in mutated]==[len(b.encode(q)) for q in questions],
            'changed control shape')
    other = b.forward(prompt,mutated)[2]
    check['unchanged_branch_max'] = err(other[:3], scores[:3])
    check['modified_branch_max'] = err(other[3:], scores[3:])
    require(check['unchanged_branch_max']<1e-4 and check['modified_branch_max']>.01,
            f'branch isolation check failed {check}')
    b.close()
    check['adapters'] = {}
    for stage in 'RHF':
        path = adapters/(stage+'.gguf')
        a,w = load_adapter(path,meta)
        delta = (torch.tensor(z) @ a.T @ w.T).numpy()
        live = Backend(model,lib,threads,adapter=path)
        new_z,new_h,new_scores,_ = live.forward(prompt,questions)
        live.close()
        check['adapters'][stage] = dict(z_max=err(new_z,z), residual_max=err(h+delta,new_h),
             native_delta_max=err(new_scores,scores), native_vs_replay=err(new_scores,restricted(h+delta)),
             native_vs_fp32=err(new_scores,proj.logits(torch.tensor(h+delta)).numpy()))
        require(err(new_z,z)<.001 and err(h+delta,new_h)<.005 and err(new_scores,scores)>1e-5,
                str(check))
    require(digest(model)==meta['model'],'changed model')
    return check


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('model',type=Path)
    parser.add_argument('bridge',type=Path)
    parser.add_argument('--threads',type=int,default=8)
    args = parser.parse_args()
    torch.set_num_threads(1)
    os.umask(0o077)
    result = audit(args.root,args.model,args.bridge,args.threads,
                   read(args.root.parent/'dev.jsonl')[4],args.root/'fit/lora')
    with (args.root/'live-check.json').open('x') as out:
        json.dump(result,out,indent=2)
    print(result)
