"""Local support scores for directed candidate triples. No labels or demonstrations."""

import hashlib
import json
from pathlib import Path
import sys
import time

from evaluation_schema import PROPERTIES
from exclusions import lines, check
from spans import parse

MODELS = ("mistral", "gliner", "example")


class Support:
    def __init__(self, path):
        from tokenizers import Tokenizer
        import onnxruntime as rt

        self.tok = Tokenizer.from_file(str(path / "tokenizer.json"))
        self.tok.no_truncation()
        self.tok.enable_padding(pad_id=self.tok.token_to_id("[PAD]"), pad_token="[PAD]")
        opts = rt.SessionOptions()
        opts.intra_op_num_threads = 3
        self.session = rt.InferenceSession(
            str(path / "model.onnx"), opts, providers=["CPUExecutionProvider"]
        )
        check(
            json.loads((path / "config.json").read_text())["id2label"]["1"]
            == "entailment",
            "label mismatch",
        )

    def margins(self, quote, s, definition, o):
        import numpy as np

        pairs = [
            (quote, f"{a} {verb} {b}.")
            for a, b in [(s, o), (o, s)]
            for verb in definition.split(" or ")
        ]
        batch = self.tok.encode_batch(pairs)
        check(max(len(t.ids) for t in batch) <= 512, "NLI input too long")
        (scores,) = self.session.run(
            None,
            dict(
                input_ids=np.array([t.ids for t in batch]),
                attention_mask=np.array([t.attention_mask for t in batch]),
            ),
        )
        margin = scores[:, 1] - np.logaddexp(scores[:, 0], scores[:, 2])
        return map(float, margin.reshape(2, -1).max(axis=1))


def verify(source, folder, split, models=MODELS):
    start = time.monotonic()
    support = Support(folder / "nli")
    outputs = [lines(folder / f"{split}-{name}.jsonl") for name in models]
    total = 0
    with (folder / f"{split}-proposals.jsonl").open("x") as f:
        for x, *answers in zip(
            lines(source / f"{split}-reserved.jsonl"), *outputs, strict=True
        ):
            check(
                x["split"] == split and all(a["id"] == x["id"] for a in answers),
                "wrong row or split",
            )
            properties = PROPERTIES[x["family"]]
            proposals, stats = {}, {}
            for name, ans in zip(models, answers, strict=True):
                if name == "example":
                    ans["format"] = "json"
                accepted, rejected = parse(x["text"], properties, ans)
                stats[name] = dict(
                    capped=ans["capped"],
                    rejected=rejected,
                    accepted=len(accepted),
                    failed=not accepted and bool(rejected or ans["capped"]),
                )
                for (s, k, o), loc in accepted.items():
                    key = (s, k, o)
                    if key not in proposals:
                        pos, neg = support.margins(
                            loc["quote"], s, properties[k - 1].split("|")[1], o
                        )
                        proposals[key] = dict(
                            triple=key,
                            models=[],
                            evidence=loc,
                            forward=pos,
                            reverse=neg,
                            span_scores={},
                        )
                    proposals[key]["models"].append(name)
                for line, scores in ans.get("scores", {}).items():
                    links, _ = parse(x["text"], properties, {"raw": line})
                    for key in links:
                        if key in proposals:
                            saved = proposals[key]["span_scores"]
                            for view, score in scores.items():
                                saved[view] = max(score, saved.get(view, 0))
            total += len(proposals)
            print(
                json.dumps(
                    dict(
                        id=x["id"],
                        text_hash=hashlib.sha256(x["text"].encode()).hexdigest(),
                        stats=stats,
                        candidates=list(proposals.values()),
                    )
                ),
                file=f,
            )
    print(split, total, round(time.monotonic() - start, 2))


if __name__ == "__main__":
    verify(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4:] or MODELS)
