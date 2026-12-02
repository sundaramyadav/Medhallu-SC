"""Conformal selective prediction for hallucination detection (Learn-then-Test, Angelopoulos et al. 2021).

We abstain when the detector's confidence c = max(s, 1-s) is below a threshold lam. On a
calibration set we choose the smallest lam (largest coverage) such that the selective error
rate is controlled: P(error | answered) <= alpha with probability >= 1 - delta, using
fixed-sequence testing from the most conservative threshold downwards with binomial p-values.
A precision-targeted variant controls the false-alarm rate among cases flagged as hallucinated.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import binom


def _pval(errors: int, n: int, alpha: float) -> float:
    # H0: true risk > alpha. p-value = P(Binom(n, alpha) <= errors)
    if n == 0:
        return 1.0
    return float(binom.cdf(errors, n, alpha))


def calibrate(scores, labels, alpha=0.1, delta=0.1, target="error", grid=None, min_answered=20, step=0.05):
    s = np.asarray(scores, float)
    y = np.asarray(labels, int)
    conf = np.maximum(s, 1 - s)
    pred = (s >= 0.5).astype(int)
    if grid is None:
        # Pre-specified coarse sequence of coverage levels (step, 2*step, ..., 1). A per-point grid
        # starts the fixed sequence at a handful of answered items, where no binomial test can
        # reject, so the procedure stops at the first step and always abstains.
        cov = np.arange(step, 1 + 1e-9, step)
        grid = np.quantile(conf, 1 - cov, method="higher")
    grid = np.sort(np.unique(grid))[::-1]
    chosen = None
    for lam in grid:  # fixed-sequence: from conservative (few answered) to permissive
        ans = conf >= lam
        if target == "precision":  # control false alarms among predicted-hallucinated
            m = ans & (pred == 1)
            errs, n = int(((y == 0) & m).sum()), int(m.sum())
        else:
            errs, n = int((pred[ans] != y[ans]).sum()), int(ans.sum())
        if n < min_answered:
            continue
        if _pval(errs, n, alpha) <= delta:
            chosen = lam
        else:
            break
    return chosen


def apply(scores, lam):
    s = np.asarray(scores, float)
    pred = (s >= 0.5).astype(int)
    if lam is None:
        return np.full_like(pred, 2)
    pred[np.maximum(s, 1 - s) < lam] = 2
    return pred


def risk_coverage(scores, labels):
    """Selective risk vs. coverage curve and AURC (lower is better)."""
    s = np.asarray(scores, float)
    y = np.asarray(labels, int)
    conf = np.maximum(s, 1 - s)
    order = np.argsort(-conf)
    err = ((s >= 0.5).astype(int) != y)[order]
    cov = np.arange(1, len(y) + 1) / len(y)
    risk = np.cumsum(err) / np.arange(1, len(y) + 1)
    return cov, risk, float(np.trapezoid(risk, cov) if hasattr(np, "trapezoid") else np.trapz(risk, cov))
