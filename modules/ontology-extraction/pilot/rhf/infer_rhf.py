"""Use a private three-adapter run on new, unlabeled, two-property JSONL inputs."""
import argparse
import json
import os
from pathlib import Path

import torch

from backend import Backend
from cache import extract
from data import digest, read, require, write
from fit import Projection, load_adapter
from natural import multiword
from task import decode, nodes


@torch.no_grad()
def infer(b, projection, weights, cuts, item, extended):
    row = {k:item[k] for k in ('id','text','schema')}
    aliases = {}
    if extended:
        row,aliases = multiword(dict(row,facts=[]))
    z,h,_,_ = extract(b,row)
    z,h = torch.from_numpy(z),torch.from_numpy(h)
    for i,(stage,_) in enumerate(nodes(row['text'])):
        if weights:
            a,w = weights[stage]
            h[i] += w @ (a @ z[i])
    preds = decode(row['text'],projection(h).numpy(),cuts)
    return dict(id=item['id'],facts=[[aliases.get(s,s),p,aliases.get(o,o)] for p,s,o in sorted(preds)])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('model',type=Path)
    parser.add_argument('bridge',type=Path)
    parser.add_argument('input',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--threads',type=int,default=8)
    parser.add_argument('--base',action='store_true')
    parser.add_argument('--multiword',action='store_true')
    args = parser.parse_args()
    os.umask(0o077)
    torch.set_num_threads(1)
    root = args.root
    proj = Projection(root)
    info = json.loads((root/'fit/lock.json').read_text())
    require(info['model']==proj.meta['model']==digest(args.model),'wrong model')
    arm = 'base' if args.base else 'lora'
    method = info['methods'][arm]
    weights = {}
    if not args.base:
        for stage in 'RHF':
            path = root/'fit'/arm/(stage+'.gguf')
            require(digest(path)==method['artifacts'][path.name], 'changed adapter')
            weights[stage] = load_adapter(path,proj.meta)
    b = Backend(args.model,args.bridge,args.threads)
    try:
        predictions = [infer(b,proj,weights,method['cuts'],row,args.multiword) for row in read(args.input)]
        write(args.output,predictions)
    finally:
        b.close()


if __name__ == '__main__':
    main()
