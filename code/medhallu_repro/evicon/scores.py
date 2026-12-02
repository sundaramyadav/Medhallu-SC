"""Training-free scores (PV and KCS)."""
import numpy as np

EPS = 1e-6


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return np.log(p) - np.log1p(-p)


def sigmoid(x):
    return 1 / (1 + np.exp(-np.asarray(x, dtype=float)))


def kcs(p_with, p_without, beta: float = 1.0):
    """Knowledge-contrastive score, returned as a probability-like value in (0,1).

    beta = 0 recovers the plain with-knowledge verdict. This is the verification analogue of
    context-aware decoding (Shi et al., 2024): (1+beta) log-odds with evidence minus beta
    log-odds from the parametric prior alone.
    """
    return sigmoid((1 + beta) * logit(p_with) - beta * logit(p_without))
