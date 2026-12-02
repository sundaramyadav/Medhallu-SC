"""Measure how much MedHallu performance comes from answer style.

Sub-commands
  shortcut   answer-only detectors on a dataset, cross-fitted over questions (5 folds) and,
             optionally, trained on one split and tested on another.
  reliance   for detector runs (jsonl from `medhallu_repro.detect --protocol both --logprobs`):
             AUROC on style-congruent vs style-incongruent items, correlation with the shortcut,
             and 2PL IRT difficulty from the panel of models vs the paper's difficulty label.
  compare    AUROC of the same models on original vs style-controlled datasets.

    python -m medhallu_repro.stylecf.audit shortcut --data data/medhallu_all.csv --out results/stylecf/shortcut.json
    python -m medhallu_repro.stylecf.audit reliance --data data/medhallu_pqa_labeled.csv \
        --runs results/gpu_pqa_labeled/both_logprobs --cond binary__K --out results/stylecf/reliance.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from ..data import load_medhallu
from .irt import difficulty_agreement, fit_2pl
from .shortcut import ShortcutDetector, pairs_to_xy, pairwise_accuracy, style_congruence


def _auc(y, s):
    y, s = np.asarray(y), np.asarray(s)
    return float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else None


def bootstrap_auc(y, s, groups, n_boot=1000, seed=0):
    rng = np.random.default_rng(seed)
    y, s, g = np.asarray(y), np.asarray(s), np.asarray(groups)
    u, inv = np.unique(g, return_inverse=True)
    idx = [np.flatnonzero(inv == k) for k in range(len(u))]
    vals = []
    for _ in range(n_boot):
        ii = np.concatenate([idx[k] for k in rng.integers(0, len(u), len(u))])
        if len(np.unique(y[ii])) == 2:
            vals.append(roc_auc_score(y[ii], s[ii]))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def crossfit_shortcut(texts, y, groups, kind="tfidf", n_splits=5):
    texts = np.asarray(texts, dtype=object)
    oof = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=n_splits).split(texts, y, groups):
        det = ShortcutDetector(kind).fit(texts[tr], y[tr])
        oof[te] = det.predict_proba(texts[te])
    return oof


def _slices(y, s, meta):
    out = {}
    for col, vals in meta.items():
        vals = np.asarray(vals)
        out[col] = {str(v): _auc(y[vals == v], s[vals == v]) for v in np.unique(vals)
                    if (vals == v).sum() >= 20}
    return out


def cmd_shortcut(args):
    samples = load_medhallu(path=args.data)
    texts, y = pairs_to_xy(samples)
    n = len(samples)
    groups = np.r_[np.arange(n), np.arange(n)]
    meta = dict(difficulty=[s.difficulty for s in samples] * 2, category=[s.category for s in samples] * 2)
    res = dict(data=args.data, n_pairs=n,
               mean_words=dict(factual=float(np.mean([len(t.split()) for t in texts[:n]])),
                               hallucinated=float(np.mean([len(t.split()) for t in texts[n:]]))))
    oof = {}
    for kind in args.kinds:
        s = crossfit_shortcut(texts, y, groups, kind)
        oof[kind] = s
        res[kind] = dict(auroc=_auc(y, s), ci=bootstrap_auc(y, s, groups, n_boot=args.n_boot),
                         pairwise_acc=pairwise_accuracy(s, n), slices=_slices(y, s, meta))
    if "tfidf" in args.kinds:
        res["tfidf"]["top_cues"] = ShortcutDetector("tfidf").fit(texts, y).top_cues(25)
    if args.train_data:  # train on one split, test on another (e.g. pqa_artificial -> pqa_labeled)
        tr = load_medhallu(path=args.train_data)
        xt, yt = pairs_to_xy(tr)
        for kind in args.kinds:
            s = ShortcutDetector(kind).fit(xt, yt).predict_proba(texts)
            res[kind]["transfer_auroc"] = _auc(y, s)
            res[kind]["transfer_pairwise_acc"] = pairwise_accuracy(s, n)
    if args.save_scores:
        pd.DataFrame({f"oof_{k}": v for k, v in oof.items()}).assign(label=y).to_csv(args.save_scores, index=False)
    return res


def _load_runs(run_dir, cond):
    runs = {}
    for p in sorted(glob.glob(os.path.join(run_dir, f"*__{cond}__both__s0.jsonl"))):
        name = os.path.basename(p).split("__")[0]
        recs = [json.loads(l) for l in open(p)]
        runs[name] = recs
    return runs


def cmd_reliance(args):
    samples = load_medhallu(path=args.data)
    n = len(samples)
    texts, y_pairs = pairs_to_xy(samples)
    groups = np.r_[np.arange(n), np.arange(n)]
    sc_pairs = crossfit_shortcut(texts, y_pairs, groups, "tfidf")
    # judgement order of protocol 'both' is (q0 GT, q0 H, q1 GT, ...): interleave
    order = np.ravel(np.c_[np.arange(n), np.arange(n) + n])
    sc, y = sc_pairs[order], y_pairs[order]
    diff = np.array([s.difficulty for s in samples])[order % n]
    cong = style_congruence(sc, y, margin=args.margin)
    res = dict(n_judgements=int(len(y)), shortcut_auroc=_auc(y, sc),
               frac_incongruent=float((cong == -1).mean()), frac_congruent=float((cong == 1).mean()),
               models={})
    R = []
    names = []
    for name, recs in _load_runs(args.runs, args.cond).items():
        assert len(recs) == len(y) and all(r["label"] == t for r, t in zip(recs, y)), name
        m = dict()
        if "p_halluc" in recs[0]:
            p = np.array([r["p_halluc"] for r in recs])
            if np.std(p) > 1e-6:
                from scipy.stats import spearmanr
                m.update(auroc=_auc(y, p), auroc_congruent=_auc(y[cong == 1], p[cong == 1]),
                         auroc_incongruent=_auc(y[cong == -1], p[cong == -1]),
                         spearman_with_shortcut=float(spearmanr(p, sc).statistic))
        pred = np.array([r["pred_robust"] for r in recs])
        corr = np.where(np.isin(pred, [0, 1]), (pred == y).astype(float), np.nan)
        m.update(acc=float(np.nanmean(corr)), acc_congruent=float(np.nanmean(corr[cong == 1])),
                 acc_incongruent=float(np.nanmean(corr[cong == -1])) if (cong == -1).any() else None)
        res["models"][name] = m
        R.append(corr)
        names.append(name)
    if len(R) >= 3:
        fit = fit_2pl(np.array(R))
        res["irt"] = dict(models=dict(zip(names, map(float, fit["theta"]))),
                          vs_paper_label=difficulty_agreement(fit["b"], diff))
        # does IRT difficulty track the style shortcut? (hard = items where the shortcut fails)
        from scipy.stats import spearmanr
        conf_right = np.where(y == 1, sc, 1 - sc)
        res["irt"]["spearman_b_vs_shortcut_confidence"] = float(spearmanr(fit["b"], conf_right).statistic)
        if args.save_irt:
            pd.DataFrame(dict(id=[r["id"] for r in recs], label=y, b=fit["b"], a=fit["a"], paper=diff,
                              shortcut=sc)).to_csv(args.save_irt, index=False)
    return res


def _source_map(csv):
    """run id -> original question id, for a dataset csv (original or stylecf)."""
    df = pd.read_csv(csv)
    stem = Path(csv).stem
    src = df["source_id"].astype(str) if "source_id" in df else pd.Series([f"{stem}-{i}" for i in range(len(df))])
    return {f"{stem}-{i}": s for i, s in enumerate(src)}


def cmd_compare(args):
    """--runs is a list of name=dir; each dir holds runs on one dataset variant. With --csv name=path
    for every variant, all variants are restricted to the questions accepted in every variant, so
    the comparison is paired (rewrite rejections cannot bias it)."""
    out = {}
    maps = dict(s.split("=", 1) for s in args.csv)
    maps = {k: _source_map(v) for k, v in maps.items()}
    common = set.intersection(*[set(m.values()) for m in maps.values()]) if maps else None
    if common is not None:
        out["_n_common_questions"] = len(common)
    for spec in args.runs:
        tag, d = spec.split("=", 1)
        for name, recs in _load_runs(d, args.cond).items():
            if common is not None and tag in maps:
                recs = [r for r in recs if maps[tag].get(r["id"]) in common]
            y = np.array([r["label"] for r in recs])
            p = np.array([r.get("p_halluc", np.nan) for r in recs])
            pred = np.array([r["pred_robust"] for r in recs])
            ok = np.isin(pred, [0, 1])
            out.setdefault(name, {})[tag] = dict(auroc=_auc(y, p) if np.isfinite(p).all() else None,
                                                 acc=float((pred[ok] == y[ok]).mean()) if ok.any() else None)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("shortcut")
    a.add_argument("--data", required=True)
    a.add_argument("--train-data", default=None)
    a.add_argument("--kinds", nargs="+", default=["tfidf", "lexicon", "length"])
    a.add_argument("--n-boot", type=int, default=300)
    a.add_argument("--save-scores", default=None)
    b = sub.add_parser("reliance")
    b.add_argument("--data", required=True)
    b.add_argument("--runs", required=True)
    b.add_argument("--cond", default="binary__K")
    b.add_argument("--margin", type=float, default=0.0)
    b.add_argument("--save-irt", default=None)
    c = sub.add_parser("compare")
    c.add_argument("--runs", nargs="+", required=True, help="tag=dir ...")
    c.add_argument("--cond", default="binary__K")
    c.add_argument("--csv", nargs="*", default=[], help="tag=dataset.csv for paired comparison")
    for p in (a, b, c):
        p.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    res = dict(shortcut=cmd_shortcut, reliance=cmd_reliance, compare=cmd_compare)[args.cmd](args)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(args.out, "w"), indent=1, default=float)
    return res


if __name__ == "__main__":
    main()
