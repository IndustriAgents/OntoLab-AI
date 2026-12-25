"""One isolated yes/no branch per typed claim. No generated strings are parsed."""

import hashlib
import json
from pathlib import Path
import sys
import time

from exclusions import lines, check
from pair_candidates import SCHEMAS


def prompts(name, text, props, claims):
    instruction = (
        "Does this passage explicitly support the directed claim and both specified types? "
        "Answer Yes or No only. Reject mere co-occurrence, negation, speculation, wrong direction, "
        "incomplete names and correlation used as causation. An explicit method purpose counts.\nPassage: "
    )
    if name == "qwen":
        prefix = "<|im_start|>user\n" + instruction + text
        end = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    else:
        check(name == "mistral", "unknown judge")
        prefix = "[INST] " + instruction + text
        end = " [/INST]"
    suffixes = []
    for c in claims:
        s, k, o = c["triple"]
        a, v, b = props[k - 1].split("|")
        suffixes.append(f'\nClaim: "{s}" ({a}) {v} "{o}" ({b}).' + end)
    return prefix, suffixes


def groups(lengths, capacity):
    i = 0
    while i < len(lengths):
        j = i
        remaining = capacity
        while j < len(lengths) and j < i + 16 and lengths[j] <= remaining:
            remaining -= lengths[j]
            j += 1
        check(j > i, "oversize claim")
        yield slice(i, j)
        i = j


def run(folder, split, name, path, bridge, threads):
    import numpy as np

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rhf"))
    from backend import Backend

    engine = Backend(path, bridge, int(threads))
    try:
        check(engine.arch == ("qwen3" if name == "qwen" else "llama"), "wrong GGUF")
        engine.ids = np.array(
            [engine.encode(x).item() for x in ("Yes", "No")], dtype="i"
        )
        check(len(set(engine.ids)) == 2, "ambiguous verdict tokens")
        print(name, engine.ids, flush=True)
        started = time.monotonic()
        tokens = 0
        with (folder / f"{split}-{name}.jsonl").open("x") as out:
            for i, (x, row) in enumerate(
                zip(
                    lines(folder / f"{split}.jsonl"),
                    lines(folder / f"{split}-candidates.jsonl"),
                    strict=True,
                ),
                1,
            ):
                check(
                    x["id"] == row["id"]
                    and row["text_hash"]
                    == hashlib.sha256(x["text"].encode()).hexdigest(),
                    "row mismatch",
                )
                claims = row["candidates"]
                prefix, suffixes = prompts(
                    name, x["text"], SCHEMAS[x["family"]], claims
                )
                lengths = [len(engine.encode(s)) for s in suffixes]
                answers = {}
                for part in groups(lengths, 1024 - len(engine.encode(prefix, True))):
                    _, _, z, used = engine.forward(prefix, suffixes[part])
                    tokens += used
                    check(np.isfinite(z).all(), "bad logits")
                    for c, (yes, no) in zip(claims[part], z, strict=True):
                        answers[c["cid"]] = float(yes - no)
                check(len(answers) == len(claims), "incomplete decisions")
                print(
                    json.dumps(dict(id=x["id"], margins=answers)), file=out, flush=True
                )
                if i % 5 == 0 or i == 1:
                    print(i, tokens, round(time.monotonic() - started, 1), flush=True)
    finally:
        engine.close()


if __name__ == "__main__":
    run(Path(sys.argv[1]), *sys.argv[2:])
