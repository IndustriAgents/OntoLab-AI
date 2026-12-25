"""Train and export three actual block-local LoRAs. Fit exclusively on synthetic train."""
import argparse
import json
import math
import os
from pathlib import Path

import gguf
import numpy as np
import torch
import torch.nn.functional as F

from data import digest, read, require
from metrics import calibrate, evaluate
from task import gold, nodes

ARMS = {'lora':17, 'seed29':29, 'seed41':41, 'shuffled':17, 'probe':17}
ZERO = dict.fromkeys('RHF', 0.)
RANK = 8


class Batch:
    def __init__(self, rows, directory):
        self.rows = rows
        parts, masks, targets, stages = [], [], [], []
        self.lengths = []
        for row in rows:
            truth = gold(row)
            path = directory/(row['id']+'.npz')
            require(path.parent == directory, 'invalid ID')
            with np.load(path) as a:
                parts.append(tuple(torch.from_numpy(a[k]) for k in ('z','h','scores')))
            items = list(nodes(row['text']))
            self.lengths.append(len(items))
            require(len(items)==len(parts[-1][0]), 'shape mismatch')
            for stage, keys in items:
                mask, target = [False]*7, [0.]*7
                for col,key in keys.items():
                    mask[col] = True
                    target[col] = float(any(k[:len(key)]==key for k in truth))
                stages.append(stage)
                masks.append(mask)
                targets.append(target)
        self.z, self.h, self.native = [torch.cat(a) for a in zip(*parts)]
        self.mask = torch.tensor(masks)
        self.y = torch.tensor(targets)
        self.idx = {s:torch.tensor([i for i,k in enumerate(stages) if k==s]) for s in 'RHF'}

    def matrices(self, margins):
        return [v.detach().numpy() for v in torch.split(margins,self.lengths)]


class Projection:
    def __init__(self, root):
        self.meta = json.loads((root/'model.json').read_text())
        self.eps = self.meta['eps']
        with np.load(root/'output.npz') as data:
            self.norm = torch.tensor(data['norm'])
            self.w = torch.tensor(data['weights'])

    def normalized(self,h):
        return h * torch.rsqrt(h.square().mean(1,keepdim=True)+self.eps) * self.norm

    def logits(self,h):
        return self.normalized(h) @ self.w.T

    def __call__(self,h):
        scores = self.logits(h)
        return scores - scores[:,:1]


def export(path, meta, a, b):
    # GGML dimensions are reversed relative to numpy. alpha == rank, scale == 1.
    writer = gguf.GGUFWriter(path, meta['arch'])
    writer.add_type(gguf.GGUFType.ADAPTER)
    writer.add_string(gguf.Keys.Adapter.TYPE, 'lora')
    writer.add_float32(gguf.Keys.Adapter.LORA_ALPHA, float(RANK))
    name = f"blk.{meta['layer']}.ffn_down.weight"
    writer.add_tensor(name+'.lora_a', a.contiguous().numpy())
    writer.add_tensor(name+'.lora_b', b.contiguous().numpy())
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def load_adapter(path, meta):
    reader = gguf.GGUFReader(path)
    require(reader.fields['general.architecture'].contents()==meta['arch'], 'adapter architecture')
    require(reader.fields['adapter.lora.alpha'].contents()==RANK, 'adapter scale')
    tensors = {t.name:torch.tensor(t.data.copy()) for t in reader.tensors}
    key = f"blk.{meta['layer']}.ffn_down.weight.lora_"
    return tensors[key+'a'], tensors[key+'b']


def predict(batch, projection, folder, arm):
    logits = projection(batch.h)
    if arm == 'base':
        return batch.matrices(logits)
    for stage,idx in batch.idx.items():
        if arm == 'probe':
            w = torch.tensor(np.load(folder/(stage+'.npy')))
            logits[idx] = projection.normalized(batch.h[idx]) @ w.T
        else:
            a,b = load_adapter(folder/(stage+'.gguf'), projection.meta)
            logits[idx] = projection(batch.h[idx]+F.linear(F.linear(batch.z[idx],a),b))
    return batch.matrices(logits)


def train_stage(train, dev, projection, stage, arm, folder):
    torch.manual_seed(ARMS[arm] + 'RHF'.index(stage))
    it, iv = train.idx[stage], dev.idx[stage]
    z,h,m,y = train.z[it],train.h[it],train.mask[it],train.y[it]
    vz,vh,vm,vy = dev.z[iv],dev.h[iv],dev.mask[iv],dev.y[iv]
    if arm == 'shuffled':
        # Preserve stage, option mask and class prevalence.
        for pattern in m.unique(dim=0):
            group = torch.where((m==pattern).all(1))[0]
            y[group] = y[group[torch.randperm(len(group))]]
    if arm == 'probe':
        std = projection.normalized(h).square().mean(0).sqrt().clamp_min(.01)
        w = torch.zeros((7,h.size(1)),requires_grad=True)
        opt = torch.optim.AdamW([w], lr=.0005)

        def score(z,h):
            return F.linear(projection.normalized(h)/std,w)
    else:
        # Fixed feature rescaling improves conditioning. Fold it into A at export.
        std = z.square().mean(0).sqrt().clamp_min(.001)
        scale = h.square().mean().sqrt()/projection.norm.square().mean().sqrt()
        a = (torch.randn(RANK,z.size(1))/math.sqrt(z.size(1))).requires_grad_()
        b = torch.zeros((h.size(1),RANK),requires_grad=True)
        opt = torch.optim.AdamW([a,b], lr=.001, weight_decay=.01)

        def score(z,h):
            return projection(h + F.linear(F.linear(z/std,a),b)*scale)

    def loss(z,h,m,y):
        return F.binary_cross_entropy_with_logits(score(z,h)[m], y[m])

    history, best = [], float('inf')
    for epoch in range(1,17):
        for ids in torch.randperm(len(z)).split(64):
            opt.zero_grad(set_to_none=True)
            loss(z[ids],h[ids],m[ids],y[ids]).backward()
            opt.step()
        if epoch in {2,5,10,16}:
            with torch.no_grad():
                value = loss(vz,vh,vm,vy).item()
                history.append((epoch,value))
                if value < best:
                    best, chosen = value, epoch
                    state = ((w/std).clone(),) if arm == 'probe' else ((a/std).clone(),(b*scale).clone())
    require(math.isfinite(best), 'no finite checkpoint')
    if arm=='probe':
        np.save(folder/(stage+'.npy'),state[0].numpy())
    else:
        export(folder/(stage+'.gguf'),projection.meta,*state)
        restored = load_adapter(folder/(stage+'.gguf'),projection.meta)
        require(all(torch.equal(t,u) for t,u in zip(state,restored)), 'adapter round trip')
    return dict(train_queries=len(z),positive=int(y.sum()),active=int(m.sum()),
                validation_bce=history,epoch=chosen)


def inputs(root, split):
    report = json.loads((root.parent/'audit.json').read_text())
    path = root.parent/(split+'.jsonl')
    sha = digest(path)
    expected = report['train'] if split=='train' else report['screened']['0-dev.jsonl']['sha256']
    require(sha==expected==(root/split/'input.sha256').read_text(),'unaudited input')
    return Batch(read(path),root/split)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    args = parser.parse_args()
    root = args.root
    os.umask(0o077)
    torch.set_num_threads(3)
    projection = Projection(root)
    for source,sha in projection.meta['code'].items():
        require(digest(Path(__file__).with_name(source)) == sha, 'cache code changed')
    train,dev = inputs(root,'train'),inputs(root,'dev')
    out = root/'fit'
    out.mkdir()
    report = {'config':dict(rank=RANK,seeds=ARMS,torch=str(torch.__version__)),
              'audit':digest(root.parent/'audit.json'),'model':projection.meta['model'],
              'base_native_max_diff':(projection.logits(dev.h)-dev.native).abs().max().item(),
              'methods':{}}
    for arm in ('base', *ARMS):
        folder = out/arm
        folder.mkdir()
        info = {}
        if arm!='base':
            for stage in 'RHF':
                info[stage] = train_stage(train,dev,projection,stage,arm,folder)
                print(arm,stage,info[stage],flush=True)
        scores = predict(dev,projection,folder,arm)
        cuts = calibrate(dev.rows,scores)
        info.update(cuts=cuts, raw=evaluate(dev.rows,scores,ZERO)[0],
                    calibrated=evaluate(dev.rows,scores,cuts)[0],
                    artifacts={f.name:digest(f) for f in folder.iterdir()})
        print(arm, cuts, info['raw']['f1'], info['calibrated']['f1'], flush=True)
        report['methods'][arm] = info
    (out/'lock.json').write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__ == '__main__':
    main()
