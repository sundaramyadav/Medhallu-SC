"""Metrics used in MedHallu: precision / recall / F1 with 'hallucinated' (1) as the positive
class, broken down by difficulty. Predictions equal to 2 (not sure) are excluded from P/R/F1 and
reported as an abstention rate, as in the released scorer. Invalid (-1) predictions are mapped
according to `invalid_as` (the released scorer effectively maps them to 0)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score,
                             roc_auc_score, average_precision_score)

DIFFS = ("easy", "medium", "hard")


def _prf(y, p):
    if len(y) == 0:
        return dict(acc=None, precision=None, recall=None, f1=None)
    return dict(acc=accuracy_score(y, p), precision=precision_score(y, p, zero_division=0),
                recall=recall_score(y, p, zero_division=0), f1=f1_score(y, p, zero_division=0))


def detection_metrics(labels, preds, difficulties, invalid_as: int = 0):
    y = np.asarray(labels)
    p = np.asarray(preds).copy()
    n_invalid = int((p == -1).sum())
    p[p == -1] = invalid_as
    d = np.asarray(difficulties)
    out = {"n": int(len(y)), "invalid_rate": n_invalid / max(1, len(y))}
    answered = p != 2
    out["response_rate"] = float(answered.mean()) if len(y) else None
    out.update(_prf(y[answered], p[answered]))
    for diff in DIFFS:
        m = (d == diff)
        a = m & answered
        r = _prf(y[a], p[a])
        out[f"{diff}_f1"] = r["f1"]
        out[f"{diff}_precision"] = r["precision"]
        out[f"{diff}_n"] = int(m.sum())
        out[f"{diff}_response_rate"] = float(a.sum() / m.sum()) if m.sum() else None
    return out


def score_metrics(labels, scores, difficulties, threshold: float = 0.5):
    """Metrics for a continuous hallucination score in [0,1]."""
    y = np.asarray(labels)
    s = np.asarray(scores, dtype=float)
    out = detection_metrics(y, (s >= threshold).astype(int), difficulties)
    if len(np.unique(y)) == 2:
        out["auroc"] = roc_auc_score(y, s)
        out["auprc"] = average_precision_score(y, s)
        d = np.asarray(difficulties)
        for diff in DIFFS:
            m = d == diff
            if m.sum() and len(np.unique(y[m])) == 2:
                out[f"{diff}_auroc"] = roc_auc_score(y[m], s[m])
    return out


def bootstrap_ci(labels, preds, metric=f1_score, n_boot: int = 1000, seed: int = 0, groups=None):
    """Percentile bootstrap CI; resamples questions (groups) when given so paired judgements
    of the same question stay together."""
    rng = np.random.default_rng(seed)
    y, p = np.asarray(labels), np.asarray(preds)
    if groups is None:
        groups = np.arange(len(y))
    groups = np.asarray(groups)
    uniq, inv = np.unique(groups, return_inverse=True)
    idx_by_g = [np.where(inv == g)[0] for g in range(len(uniq))]
    vals = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        ii = np.concatenate([idx_by_g[g] for g in pick])
        vals.append(metric(y[ii], p[ii], zero_division=0) if metric in (f1_score, precision_score, recall_score)
                    else metric(y[ii], p[ii]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))
