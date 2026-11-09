"""Detection and calibration metrics with bootstrap confidence intervals."""
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


def eer(y, s):
    fpr, tpr, _ = roc_curve(y, s)
    i = np.nanargmin(np.abs(fpr - (1 - tpr)))
    return float((fpr[i] + 1 - tpr[i]) / 2)


def tpr_at_fpr(y, s, target=0.01):
    fpr, tpr, _ = roc_curve(y, s)
    return float(tpr[fpr <= target].max()) if (fpr <= target).any() else 0.0


def ece(y, p, bins=15):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    return float(sum((idx == b).mean() * abs(y[idx == b].mean() - p[idx == b].mean()) for b in range(bins) if (idx == b).any()))


def summary(y, p, thr=0.5):
    y = np.asarray(y); p = np.asarray(p)
    pred = p >= thr
    return dict(n=len(y), auc=float(roc_auc_score(y, p)), eer=eer(y, p), tpr_at_1fpr=tpr_at_fpr(y, p),
                acc=float((pred == y).mean()), bal_acc=float((pred[y == 1].mean() + (~pred[y == 0]).mean()) / 2),
                tpr=float(pred[y == 1].mean()), tnr=float((~pred[y == 0]).mean()),
                brier=float(((p - y) ** 2).mean()), ece=ece(y, p))


def bootstrap_ci(y, p, fn=roc_auc_score, n=500, seed=0):
    rng = np.random.default_rng(seed); y = np.asarray(y); p = np.asarray(p); vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i])) == 2:
            vals.append(fn(y[i], p[i]))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]
