"""Fusion tool-subset selection by nested cross-validation on out-of-fold scores (README §6.9). Pure function, no data loading."""
import itertools

import numpy as np
from sklearn.linear_model import LogisticRegression


def _logit(p): p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6); return np.log(p / (1 - p))


def balanced_weights(y):
    y = np.asarray(y); return np.where(y == 1, 0.5 / (y == 1).mean(), 0.5 / (y == 0).mean())


def select_subset(oof, y, fold, base, optional, n_folds=4, tie=0.001):
    """Pick BASE + any subset of OPTIONAL tools. For every candidate subset, a class-balanced logistic fusion is refitted without
    fold k and scored on fold k (folds are generator groups), so neither held-out data nor an in-sample fusion fit is used.
    Criterion: mean balanced accuracy at 0.5 over the folds; candidates within `tie` of the best go to the smallest subset.
    Returns (selected subset, {subset: score})."""
    y, fold, res = np.asarray(y), np.asarray(fold), {}
    for r in range(len(optional) + 1):
        for opt in itertools.combinations(optional, r):
            tools = tuple(base) + opt; F = np.stack([_logit(oof[t]) for t in sorted(tools)], 1); ba = []
            for k in range(n_folds):
                a, b = fold != k, fold == k
                p = LogisticRegression(C=1.0, max_iter=1000).fit(F[a], y[a], sample_weight=balanced_weights(y[a])).predict_proba(F[b])[:, 1] >= 0.5
                ba.append(0.5 * (p[y[b] == 1].mean() + (~p[y[b] == 0]).mean()))
            res[tools] = float(np.mean(ba))
    best = max(res.values())
    return min((t for t in res if res[t] >= best - tie), key=len), res
