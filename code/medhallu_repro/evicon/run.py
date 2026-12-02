"""Evaluate EviCon from detection runs.

Inputs are the per-judgement jsonl files written by `medhallu_repro.detect --logprobs` for the
same model, protocol and seed, without (noK) and with (K) knowledge. Optionally, the not-sure
runs are passed to compare prompted abstention with conformal abstention.

    python -m medhallu_repro.evicon.run --nok runs/x__binary__noK__both__s0.jsonl \
        --k runs/x__binary__K__both__s0.jsonl --split pqa_labeled --out results/evicon_x.json
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..data import load_medhallu, make_judgements
from ..metrics import detection_metrics, score_metrics
from . import conformal
from .features import EvidenceScorer, lexical_features
from .scores import kcs, logit


def load_runs(path):
    return [json.loads(l) for l in open(path)]


def cross_fit(X, y, groups, n_splits=5, C=1.0, seed=0):
    """Out-of-fold probabilities, folds grouped by question so the GT/hallucinated pair of a
    question never straddles train and test."""
    oof = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=n_splits).split(X, y, groups):
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))
        clf.fit(X[tr], y[tr])
        oof[te] = clf.predict_proba(X[te])[:, 1]
    return oof


def tune_beta_cv(p_k, p_0, y, groups, betas=(0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0), n_splits=5):
    """Pick beta on training folds (by log-loss) and apply to the held-out fold."""
    out = np.zeros(len(y))
    chosen = []
    for tr, te in GroupKFold(n_splits=n_splits).split(p_k, y, groups):
        def ll(b):
            s = np.clip(kcs(p_k[tr], p_0[tr], b), 1e-6, 1 - 1e-6)
            return -np.mean(y[tr] * np.log(s) + (1 - y[tr]) * np.log(1 - s))
        b = min(betas, key=ll)
        chosen.append(b)
        out[te] = kcs(p_k[te], p_0[te], b)
    return out, chosen


def calibrate_threshold_cv(scores, y, groups, n_splits=5):
    """Choose the decision threshold maximising F1 on training folds (no test leakage)."""
    from sklearn.metrics import f1_score
    out = np.zeros(len(y), dtype=int)
    for tr, te in GroupKFold(n_splits=n_splits).split(scores, y, groups):
        grid = np.quantile(scores[tr], np.linspace(0.02, 0.98, 49))
        t = max(grid, key=lambda g: f1_score(y[tr], (scores[tr] >= g).astype(int), zero_division=0))
        out[te] = (scores[te] >= t).astype(int)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--nok", required=True)
    ap.add_argument("--k", required=True)
    ap.add_argument("--notsure-k", default=None, help="optional prompted not-sure run with knowledge")
    ap.add_argument("--split", default="pqa_labeled")
    ap.add_argument("--data-path", default=None)
    ap.add_argument("--protocol", default="both")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-nli", action="store_true")
    ap.add_argument("--no-embed", action="store_true")
    ap.add_argument("--nli-model", default="microsoft/deberta-large-mnli")
    ap.add_argument("--feat-cache", default=None, help="parquet cache of the model-independent evidence features")
    ap.add_argument("--alpha", type=float, nargs="+", default=[0.05, 0.10, 0.15])
    ap.add_argument("--delta", type=float, default=0.1)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    samples = load_medhallu(args.split, path=args.data_path)
    items = make_judgements(samples, protocol=args.protocol, seed=args.seed)
    r0, rk = load_runs(args.nok), load_runs(args.k)
    assert len(r0) == len(rk) == len(items), "runs must use the same split/protocol/seed"
    for a, b, it in zip(r0, rk, items):
        assert a["id"] == b["id"] == it["id"] and a["label"] == b["label"] == it["label"]
    y = np.array([it["label"] for it in items])
    d = np.array([it["difficulty"] for it in items])
    groups = np.array([it["id"] for it in items])
    p0 = np.array([r["p_halluc"] for r in r0])
    pk = np.array([r["p_halluc"] for r in rk])

    res = {}
    res["text_official_K"] = detection_metrics(y, [r["pred_official"] for r in rk], d)
    res["text_robust_K"] = detection_metrics(y, [r["pred_robust"] for r in rk], d)
    res["PV_noK@0.5"] = score_metrics(y, p0, d)
    res["PV_K@0.5"] = score_metrics(y, pk, d)
    res["PV_K@cv-threshold"] = detection_metrics(y, calibrate_threshold_cv(pk, y, groups), d)
    for b in (0.5, 1.0):
        res[f"KCS_beta{b}@0.5"] = score_metrics(y, kcs(pk, p0, b), d)
    s_kcs, betas = tune_beta_cv(pk, p0, y, groups)
    res["KCS_cvbeta@cv-threshold"] = detection_metrics(y, calibrate_threshold_cv(s_kcs, y, groups), d)
    res["KCS_cvbeta@cv-threshold"]["betas"] = betas
    res["KCS_cvbeta_scores"] = score_metrics(y, s_kcs, d)

    # Feature fusion (EviCon-L)
    import os
    if args.feat_cache and os.path.exists(args.feat_cache):
        F = pd.read_parquet(args.feat_cache)
        assert len(F) == len(items)
    else:
        if args.no_nli and args.no_embed:
            feats = [lexical_features(it["question"], it["answer"], it["knowledge"]) for it in items]
        else:
            feats = EvidenceScorer(nli_model=args.nli_model, use_nli=not args.no_nli,
                                   use_embed=not args.no_embed).features(items)
        F = pd.DataFrame(feats)
        if args.feat_cache:
            F.to_parquet(args.feat_cache)
    F["lk"], F["l0"] = logit(pk), logit(p0)
    F["kappa"] = F["lk"] - F["l0"]
    ablations = {
        "EviCon-L (PV+KCS)": ["lk", "l0", "kappa"],
        "EviCon-L (EGF only)": [c for c in F.columns if c not in ("lk", "l0", "kappa")],
        "EviCon-L (full)": list(F.columns),
    }
    fused = {}
    for name, cols in ablations.items():
        s = cross_fit(F[cols].values, y, groups)
        fused[name] = s
        res[name] = score_metrics(y, s, d)
        res[name + "@cv-threshold"] = detection_metrics(y, calibrate_threshold_cv(s, y, groups), d)

    # Conformal abstention on the full model, calibrated on half the questions, tested on the rest
    s_full = fused["EviCon-L (full)"]
    rng = np.random.default_rng(args.seed)
    uq = np.unique(groups)
    cal_q = set(rng.choice(uq, len(uq) // 2, replace=False))
    cal = np.array([g in cal_q for g in groups])
    res["conformal"] = {}
    for alpha in args.alpha:
        lam = conformal.calibrate(s_full[cal], y[cal], alpha=alpha, delta=args.delta)
        pred = conformal.apply(s_full[~cal], lam)
        m = detection_metrics(y[~cal], pred, d[~cal])
        m["lambda"] = lam
        m["selective_error"] = float((pred[pred != 2] != y[~cal][pred != 2]).mean()) if (pred != 2).any() else None
        res["conformal"][f"alpha={alpha}"] = m
    for name, s in [("PV_K", pk), ("EviCon-L (full)", s_full)]:
        res.setdefault("aurc", {})[name] = conformal.risk_coverage(s, y)[2]

    if args.notsure_k:
        rn = load_runs(args.notsure_k)
        res["prompted_notsure_K_official"] = detection_metrics(y, [r["pred_official"] for r in rn], d)
        res["prompted_notsure_K_robust"] = detection_metrics(y, [r["pred_robust"] for r in rn], d, invalid_as=2)

    json.dump(res, open(args.out, "w"), indent=1, default=float)
    for k, v in res.items():
        if isinstance(v, dict) and "f1" in v:
            print(f"{k:32s} F1={v['f1']:.3f} P={v['precision']:.3f} hard={v.get('hard_f1') or float('nan'):.3f} "
                  f"AUROC={v.get('auroc', float('nan')):.3f} resp={v['response_rate']:.2f}")
    for k, v in res["conformal"].items():
        print(f"conformal {k}: coverage={v['response_rate']:.2f} selective_err={v['selective_error']} F1={v['f1']}")
    return res


if __name__ == "__main__":
    main()
