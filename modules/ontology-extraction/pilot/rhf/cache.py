"""Cache frozen GGUF forward passes. No optimization or label-dependent queries."""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from backend import Backend
from data import digest, read, require, swap
from task import render


def extract(b, row):
    return b.forward(*render(row['text'], row['schema']))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path)
    parser.add_argument('model', type=Path)
    parser.add_argument('bridge', type=Path)
    parser.add_argument('name', choices=['mistral', 'qwen'])
    parser.add_argument('--threads', type=int, default=16)
    parser.add_argument('splits', nargs='+', choices=['train','dev','test','swap'])
    args = parser.parse_args()
    os.umask(0o077)
    root = args.folder / args.name
    root.mkdir(exist_ok=True)
    b = Backend(args.model, args.bridge, args.threads)
    sha = digest(args.model)
    require(b.arch == {'mistral':'llama','qwen':'qwen3'}[args.name], 'unexpected model')
    meta = dict(arch=b.arch, layer=b.layer, eps=b.eps, model=sha, ids=b.ids.tolist(),
                code={k:digest(Path(__file__).with_name(k)) for k in
                      ['backend.py','bridge.cpp','cache.py','task.py','data.py']})
    if (root/'model.json').exists():
        require(json.loads((root/'model.json').read_text()) == meta, 'frozen model or code changed')
    else:
        np.savez(root/'output.npz', norm=b.norm, weights=b.weights)
        (root/'model.json').write_text(json.dumps(meta, indent=2))
    for split in args.splits:
        path = args.folder / (('test' if split == 'swap' else split) + '.jsonl')
        folder = root/split
        folder.mkdir(exist_ok=True)
        lock = folder/'input.sha256'
        if lock.exists():
            require(lock.read_text() == digest(path), 'input changed')
        else:
            lock.write_text(digest(path))
        start = time.monotonic()
        tokens = 0
        for i, row in enumerate(read(path)):
            file = folder / (row['id']+'.npz')
            require(file.parent == folder, 'invalid ID')
            if file.exists():
                continue
            z, h, scores, n = extract(b, swap(row) if split == 'swap' else row)
            require(np.isfinite(scores).all(), 'nonfinite logits')
            np.savez(folder/'part.npz', z=z, h=h, scores=scores, tokens=n)
            (folder/'part.npz').replace(file)
            tokens += n
            if i % 20 == 0:
                print(split, i+1, tokens, round(tokens/(time.monotonic()-start),1), flush=True)
        print(split, 'complete', round(time.monotonic()-start,1), flush=True)
    b.close()


if __name__ == '__main__':
    main()
