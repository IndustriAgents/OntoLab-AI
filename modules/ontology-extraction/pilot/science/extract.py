"""Frozen, schema-conditioned span copying. Inputs contain no reference answers."""

import ctypes as c
import json
import os
from pathlib import Path
import sys
import time

from evaluation_schema import PROPERTIES
from exclusions import lines, check

CAP = 96
BATCH = 12


def chat(name, message):
    if name == "qwen":
        return (
            "<|im_start|>user\n"
            + message
            + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
    check(name == "mistral", "unknown model")
    return "[INST] " + message + " [/INST]"


def prompt(name, row):
    schema = "\n".join(f"{i}. {s}" for i, s in enumerate(PROPERTIES[row["family"]], 1))
    return chat(
        name,
        f"""Extract all explicitly supported directed facts matching this schema (subject type|relation|object type).
{schema}
Copy the shortest complete specific noun phrases exactly from the text. Keep multiword terms and modifiers, omit articles. No pronouns, guesses, negated or speculative claims. Preserve direction. Output only one subject|number|object per line or NONE if absent. Example format: coastal wind speed|2|wave height
Text: {row["text"]}""",
    )


class Decoder:
    def __init__(self, path, library, threads):
        lib = self.lib = c.CDLL(os.fspath(library))
        ptr, i, s = c.c_void_p, c.c_int, c.c_char_p
        lib.open_copy.argtypes = [s, i]
        lib.open_copy.restype = ptr
        lib.close_copy.argtypes = [ptr]
        lib.close_copy.restype = None
        lib.copy_batch.argtypes = [ptr, i, c.POINTER(s), i, ptr, c.POINTER(i)]
        self.ctx = lib.open_copy(os.fsencode(path), threads)
        check(self.ctx, "model load failed")

    def decode(self, messages):
        n = len(messages)
        inputs = (c.c_char_p * n)(*(msg.encode() for msg in messages))
        output = c.create_string_buffer(n * 16384)
        counts = (c.c_int * n)()
        rc = self.lib.copy_batch(self.ctx, n, inputs, CAP, output, counts)
        check(rc == 0, f"decoder error {rc}")
        for i, count in enumerate(counts):
            raw = (
                output[16384 * i : 16384 * (i + 1)]
                .split(b"\0")[0]
                .decode(errors="replace")
            )
            yield dict(raw=raw, tokens=count, capped=count == CAP)


def run(source, destination, name, model, library, threads):
    data = list(lines(Path(source)))
    dest = Path(destination)
    check(not dest.exists(), "use a fresh prediction path")
    decoder = Decoder(model, library, int(threads))
    try:
        with dest.open("x") as f:
            for i in range(0, len(data), BATCH):
                batch = data[i : i + BATCH]
                start = time.monotonic()
                answers = list(decoder.decode([prompt(name, row) for row in batch]))
                elapsed = time.monotonic() - start
                for row, ans in zip(batch, answers, strict=True):
                    print(json.dumps(dict(id=row["id"], **ans)), file=f)
                f.flush()
                print(
                    name,
                    i + len(batch),
                    round(elapsed, 2),
                    sum(a["tokens"] for a in answers),
                    flush=True,
                )
    finally:
        decoder.lib.close_copy(decoder.ctx)


if __name__ == "__main__":
    run(*sys.argv[1:])
