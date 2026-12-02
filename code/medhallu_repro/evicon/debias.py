"""Length-matched evaluation subset for MedHallu.

Hallucinated answers are systematically shorter than ground-truth answers, so answer length alone
separates the classes. We keep a subset in which the word-count distribution of hallucinated and
non-hallucinated answers is identical (coarsened exact matching on word-count bins), and report
every detector on it. On this subset a length-only classifier is at chance by construction.
"""
from __future__ import annotations

import numpy as np


def length_matched_mask(answers, labels, bin_width: int = 4, seed: int = 0):
    rng = np.random.default_rng(seed)
    y = np.asarray(labels, int)
    n = np.array([len(a.split()) for a in answers])
    bins = n // bin_width
    keep = np.zeros(len(y), bool)
    for b in np.unique(bins):
        i0 = np.flatnonzero((bins == b) & (y == 0))
        i1 = np.flatnonzero((bins == b) & (y == 1))
        k = min(len(i0), len(i1))
        if k:
            keep[rng.choice(i0, k, replace=False)] = True
            keep[rng.choice(i1, k, replace=False)] = True
    return keep
