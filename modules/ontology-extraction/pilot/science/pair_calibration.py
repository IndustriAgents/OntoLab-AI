"""Small post-hoc calibration maps. No updates to any extraction or verification model."""

import math

from confidence import sigmoid
from exclusions import check
from holdout import DEV
from pair_output import keep

ARMS = ("native_only", "native_verified", "typed_only", "qwen", "mistral", "both")
PRIMARY = "both"


def subset(rows, arm):
    check(arm in ARMS, "unknown system")
    if arm in ("native_only", "native_verified"):
        return [
            dict(x, candidates=[c for c in x["candidates"] if c["span_scores"]])
            for x in rows
        ]
    return rows


def vector(c, arm):
    views = c["span_scores"]
    confidence = max(views.values(), default=0.0)
    typed = math.sqrt(c["domain"] * c["range"])
    values = [
        1.0,
        2 * confidence,
        float(len(views) > 1),
        typed,
        c["record"],
        (c["forward"] - max(0, c["reverse"])) / 5,
    ]
    if arm in ("qwen", "both", "native_verified"):
        values.append(math.tanh(c["qwen"] / 8))
    if arm in ("mistral", "both", "native_verified"):
        values.append(math.tanh(c["mistral"] / 8))
    return values


def fit(rows, arm):
    import numpy as np

    check(
        rows and all(x["split"] == "validation" and x["family"] in DEV for x in rows),
        "held-out calibration prohibited",
    )
    pairs = [
        (vector(c, arm), tuple(c["triple"]) in x["truth"])
        for x in rows
        for c in x["candidates"]
    ]
    positives = sum(y for _, y in pairs)
    check(
        min(positives, len(pairs) - positives) >= 5, "insufficient calibration examples"
    )
    x = np.asarray([u for u, _ in pairs])
    y = np.asarray([v for _, v in pairs], dtype=float)
    w = np.zeros(x.shape[1])
    w[0] = math.log((positives + 0.5) / (len(y) - positives + 0.5))
    # Nonnegative slopes, fixed ridge penalty. Fit a separate intercept for each arm.
    step = 1 / (0.25 * np.linalg.norm(x, ord=2) ** 2 + 2)
    for _ in range(5000):
        p = 1 / (1 + np.exp(-np.clip(x @ w, -40, 40)))
        gradient = x.T @ (p - y)
        gradient[1:] += 2 * w[1:]
        nxt = w - step * gradient
        nxt[1:] = np.maximum(nxt[1:], 0)
        if np.max(np.abs(w - nxt)) < 1e-8:
            break
        w = nxt
    return dict(
        weights=w.tolist(),
        count=len(y),
        positive=positives,
        prior=(positives + 0.5) / (len(y) + 1),
    )


def scores(row, arm, weights):
    return [
        sigmoid(sum(a * b for a, b in zip(vector(c, arm), weights, strict=True)))
        for c in row["candidates"]
    ]


def select(all_rows, arm):
    rows = subset(all_rows, arm)
    folds = {}
    estimates = {}
    for family in DEV:
        cfg = fit([x for x in rows if x["family"] != family], arm)
        folds[family] = cfg
        for row in rows:
            if row["family"] == family:
                estimates[row["id"]] = scores(row, arm, cfg["weights"])
    total = sum(len(x["truth"]) for x in rows)
    max_tp = sum(
        tuple(c["triple"]) in row["truth"] for row in rows for c in row["candidates"]
    )
    grid = []
    for cutoff in (
        0,
        0.025,
        0.05,
        0.075,
        0.1,
        0.125,
        0.15,
        0.2,
        0.25,
        0.3,
        0.4,
        0.5,
        0.6,
        0.7,
        0.8,
        0.9,
    ):
        n = hits = 0
        for row in rows:
            retain = keep(row["candidates"], estimates[row["id"]], cutoff)
            n += len(retain)
            hits += sum(
                tuple(row["candidates"][i]["triple"]) in row["truth"] for i in retain
            )
        grid.append(
            dict(cutoff=cutoff, tp=hits, fp=n - hits, f1=2 * hits / max(1, n + total))
        )
    eligible = [x for x in grid if x["tp"] >= 0.60 * max_tp]
    check(eligible, "overlap suppression exceeds validation loss budget")
    best = max(eligible, key=lambda x: (x["f1"], -x["fp"]))
    return dict(**fit(rows, arm), folds=folds, grid=grid, selected=best, oof=estimates)
