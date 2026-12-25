"""Small monotone calibration layer for exact directed triples, using only validation families."""

import math

from exclusions import check
from holdout import DEV


def sigmoid(x):
    return 1 / (1 + math.exp(-max(-40, min(40, x))))


def features(candidate, model):
    # The span model is unavailable to the two standalone generation arms.
    support = candidate["span_scores"] if model in ("gliner", "union") else {}
    views = len(support) + (
        len(candidate["models"]) - int("gliner" in candidate["models"])
        if model == "union"
        else 0
    )
    return [
        1.0,
        candidate["forward"] / 4,
        -candidate["reverse"] / 4,
        3 * (max(support.values(), default=0.5) - 0.5),
        float(views > 1),
    ]


def probability(candidate, model, weights):
    return sigmoid(
        sum(x * w for x, w in zip(features(candidate, model), weights, strict=True))
    )


def fit(rows, model):
    import numpy as np

    check(
        rows and all(x["family"] in DEV and x["split"] == "validation" for x in rows),
        "calibration requires validation only",
    )
    data = [
        (features(c, model), tuple(c["triple"]) in x["truth"])
        for x in rows
        for c in x["candidates"]
    ]
    positives = sum(y for _, y in data)
    # A smoothed constant for sparse samples avoids fitting spurious slopes.
    intercept = math.log((positives + 0.5) / (len(data) - positives + 0.5))
    if min(positives, len(data) - positives) < 5:
        return [intercept, 0.0, 0.0, 0.0, 0.0]
    x = np.asarray([a for a, _ in data])
    y = np.asarray([b for _, b in data], dtype=float)
    w = np.array([intercept, 0.0, 0.0, 0.0, 0.0])
    # Projected gradient descent. Slopes are constrained and L2-regularized.
    step = 1 / (0.25 * np.linalg.norm(x, ord=2) ** 2 + 2)
    for _ in range(2000):
        p = 1 / (1 + np.exp(-np.clip(x @ w, -40, 40)))
        delta = step * (x.T @ (p - y) + 2 * w * np.array([0, 1, 1, 1, 1]))
        old = w.copy()
        w -= delta
        w[1:] = np.maximum(0, w[1:])
        if np.max(abs(w - old)) < 1e-8:
            break
    return w.tolist()


def select(rows, model):
    """Choose one cutoff on out-of-family probabilities. Always include accepting all."""
    scored, folds = [], {}
    for family in DEV:
        train = [x for x in rows if x["family"] != family]
        train_n = sum(len(x["candidates"]) for x in train)
        train_tp = sum(
            tuple(c["triple"]) in x["truth"] for x in train for c in x["candidates"]
        )
        weights = fit(train, model)
        folds[family] = dict(
            n=train_n,
            tp=train_tp,
            prior=(train_tp + 0.5) / (train_n + 1),
            weights=weights,
            scores=[],
        )
        for x in rows:
            if x["family"] == family:
                folds[family]["scores"].extend(
                    [
                        x["id"],
                        c["triple"],
                        probability(c, model, weights),
                        tuple(c["triple"]) in x["truth"],
                    ]
                    for c in x["candidates"]
                )
    sparse = any(min(f["tp"], f["n"] - f["tp"]) < 5 for f in folds.values())
    baseline = 0.0
    for f in folds.values():
        for decision in f["scores"]:
            if sparse:
                decision[2] = f["prior"]
            scored.append(tuple(decision[2:]))
            baseline += (f["prior"] - decision[3]) ** 2
    total = sum(len(x["truth"]) for x in rows)
    true = sum(y for _, y in scored)
    grid = []
    for cutoff in [
        0,
        0.025,
        0.05,
        0.075,
        0.1,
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
    ]:
        keep = [y for p, y in scored if p >= cutoff]
        hits = sum(keep)
        grid.append(
            dict(
                cutoff=cutoff,
                retained=len(keep),
                tp=hits,
                f1=2 * hits / max(1, total + len(keep)),
            )
        )
    best = (
        grid[0]
        if sparse
        else max((x for x in grid if x["tp"] >= 0.85 * true), key=lambda x: x["f1"])
    )
    prior = (true + 0.5) / (len(scored) + 1)
    weights = (
        [math.log(prior / (1 - prior)), 0.0, 0.0, 0.0, 0.0]
        if sparse
        else fit(rows, model)
    )
    return dict(
        weights=weights,
        sparse=sparse,
        folds=folds,
        prior=prior,
        prior_oof_brier=baseline / len(scored) if scored else None,
        cutoff=best["cutoff"],
        grid=grid,
        validation_f1=best["f1"],
        correct_proposals=true,
        oof_brier=sum((p - y) ** 2 for p, y in scored) / len(scored)
        if scored
        else None,
    )
