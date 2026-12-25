"""Last-block activations and vocabulary rows from the same GGUF."""
import ctypes as c
import os

import gguf
import numpy as np


class Backend:
    def __init__(self, path, bridge, threads=16, adapter=None):
        model = gguf.GGUFReader(path)
        fields = model.fields
        self.arch = fields['general.architecture'].contents()
        if self.arch not in ('llama', 'qwen3'):
            raise ValueError(self.arch)
        get = lambda k: fields[self.arch + '.' + k].contents()
        self.layer = get('block_count') - 1
        self.width = get('feed_forward_length')
        self.hidden = get('embedding_length')
        self.eps = get('attention.layer_norm_rms_epsilon')
        self.dll = lib = c.CDLL(os.fspath(bridge))
        ptr, i, s = c.c_void_p, c.c_int, c.c_char_p
        lib.start.argtypes = [s, i, s]
        lib.start.restype = ptr
        lib.finish.argtypes = [ptr]
        lib.finish.restype = None
        lib.encode.argtypes = [ptr, s, c.c_bool, ptr]
        lib.forward_rhf.argtypes = [ptr, i, ptr, ptr, ptr, i, ptr, i, ptr, i, ptr]
        self.ctx = lib.start(os.fsencode(path), threads, os.fsencode(adapter) if adapter else None)
        if not self.ctx:
            raise RuntimeError('Model or adapter failed to load')
        self.ids = np.array([self.encode((' ' if self.arch == 'qwen3' else '') + x).item() for x in 'NXYABCD'], dtype='i')
        tensors = {t.name: t for t in model.tensors}
        out = tensors['output.weight']
        self.norm = tensors['output_norm.weight'].data.copy()
        self.weights = gguf.dequantize(out.data[self.ids], out.tensor_type)

    def close(self):
        if self.ctx:
            self.dll.finish(self.ctx)
            self.ctx = None

    def encode(self, text, bos=False):
        tokens = np.empty(1024, dtype='i')
        n = self.dll.encode(self.ctx, text.encode(), bos, tokens.ctypes.data)
        if n < 1:
            raise ValueError('empty or overlong input')
        return tokens[:n]

    def forward(self, prompt, questions):
        parts = [self.encode(prompt, True)] + [self.encode(q) for q in questions]
        lengths = np.array(list(map(len, parts)), dtype='i')
        tokens = np.concatenate(parts)
        n = len(questions)
        z, h, scores = [np.empty((n, k), dtype='f') for k in (self.width, self.hidden, len(self.ids))]
        count = self.dll.forward_rhf(self.ctx, n, tokens.ctypes.data, lengths.ctypes.data,
                                     z.ctypes.data, self.width, h.ctypes.data, self.hidden,
                                     self.ids.ctypes.data, len(self.ids), scores.ctypes.data)
        if count != len(tokens):
            raise RuntimeError(f'backend error {count}')
        return z, h, scores, count
