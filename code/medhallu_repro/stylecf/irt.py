"""Model-independent difficulty via a two-parameter logistic IRT model.

MedHallu's difficulty label depends on whether a hallucination fooled three specific detectors
during construction (adversarial filtering against a fixed model set). Here difficulty is instead
estimated from how a panel of models performs: P(model m correct on item i) =
sigmoid(a_i * (theta_m - b_i)), with b_i the item difficulty and a_i its discrimination.
"""
from __future__ import annotations

import numpy as np


def fit_2pl(R, n_iter: int = 3000, lr: float = 0.05, l2: float = 0.01, seed: int = 0, one_pl: bool = False):
    """R: [n_models, n_items] array of 1 (correct), 0 (wrong), nan (missing).
    Returns dict(theta=[n_models], b=[n_items], a=[n_items]). Full-batch Adam on the
    penalised log-likelihood; theta is centred so the scale is identified."""
    R = np.asarray(R, float)
    M = ~np.isnan(R)
    Y = np.nan_to_num(R)
    rng = np.random.default_rng(seed)
    nm, ni = R.shape
    theta = rng.normal(0, 0.1, nm)
    b = np.zeros(ni)
    loga = np.zeros(ni)
    params = [theta, b, loga]
    m_ = [np.zeros_like(p) for p in params]
    v_ = [np.zeros_like(p) for p in params]
    for t in range(1, n_iter + 1):
        a = np.exp(loga) if not one_pl else np.ones(ni)
        z = a[None, :] * (theta[:, None] - b[None, :])
        p = 1 / (1 + np.exp(-np.clip(z, -30, 30)))
        g = (p - Y) * M  # d(-ll)/dz
        g_theta = (g * a[None, :]).sum(1) + l2 * theta
        g_b = -(g * a[None, :]).sum(0) + l2 * b
        g_loga = (g * z).sum(0) + l2 * loga if not one_pl else np.zeros(ni)
        for j, gr in enumerate([g_theta, g_b, g_loga]):
            m_[j] = 0.9 * m_[j] + 0.1 * gr
            v_[j] = 0.999 * v_[j] + 0.001 * gr ** 2
            params[j] -= lr * (m_[j] / (1 - 0.9 ** t)) / (np.sqrt(v_[j] / (1 - 0.999 ** t)) + 1e-8)
        theta -= theta.mean()
    return dict(theta=theta, b=b, a=np.exp(loga) if not one_pl else np.ones(ni))


def difficulty_agreement(b, labels):
    """Spearman correlation between IRT difficulty and an ordinal label (easy<medium<hard), and the
    mean IRT difficulty per label."""
    from scipy.stats import spearmanr
    order = {"easy": 0, "medium": 1, "hard": 2}
    lab = np.array([order.get(str(x), np.nan) for x in labels], float)
    ok = ~np.isnan(lab)
    rho = spearmanr(b[ok], lab[ok]).statistic
    means = {k: float(np.mean(b[lab == v])) for k, v in order.items() if (lab == v).any()}
    return dict(spearman=float(rho), mean_b=means)
