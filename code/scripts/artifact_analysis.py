"""Shortcut audit of MedHallu and the artifact-robust part of EviCon.

For every model with balanced-protocol binary runs (noK and K, with --logprobs), computes cross-fitted
AUROC of feature groups on the full set and on the length-matched subset (evicon/debias.py), with 95%
bootstrap CIs (resampling questions) for the gain of PV+KCS(+knowledge-grounded features) over PV.
Writes <results>/artifact_analysis.json and <paper>/tables/artifact.tex.

    python scripts/artifact_analysis.py --results ../results/cpu_small --paper ../paper
"""
import argparse
import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import glob
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from medhallu_repro.data import load_medhallu, make_judgements
from medhallu_repro.evicon.debias import length_matched_mask
from medhallu_repro.evicon.run import cross_fit
from medhallu_repro.evicon.scores import logit

ANS = ["lex_ans_in_q", "lex_q_in_ans", "lex_len_ratio", "lex_negation", "emb_qa", "nli_q_neutral", "len_words"]
KG = ["lex_ans_in_k", "lex_novel_numbers", "nli_max_ent", "nli_max_con", "nli_mean_ent", "nli_mean_con", "emb_ka"]
LLM = ["lk", "l0", "kappa"]


def boot_diff(y, s1, s0, groups, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    uq = np.unique(groups)
    idx = {g: np.flatnonzero(groups == g) for g in uq}
    out = []
    for _ in range(n):
        ii = np.concatenate([idx[g] for g in rng.choice(uq, len(uq))])
        if len(np.unique(y[ii])) < 2:
            continue
        out.append(roc_auc_score(y[ii], s1[ii]) - roc_auc_score(y[ii], s0[ii]))
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--paper", default=None)
    ap.add_argument("--split", default="pqa_labeled")
    a = ap.parse_args()
    R = Path(a.results)
    items = make_judgements(load_medhallu(a.split), protocol="both")
    y = np.array([i["label"] for i in items])
    g = np.array([i["id"] for i in items])
    F0 = pd.read_parquet(R / "evidence_features.parquet")
    F0["len_words"] = [len(i["answer"].split()) for i in items]
    mask = length_matched_mask([i["answer"] for i in items], y)
    res = {"n_full": int(len(y)), "n_matched": int(mask.sum()),
           "mean_words": {"factual": float(F0.len_words[y == 0].mean()), "hallucinated": float(F0.len_words[y == 1].mean())}}
    models = sorted(p.split("/")[-1].split("__")[0] for p in glob.glob(str(R / "*__binary__K__both__s0.jsonl")))
    for sub, m in [("full", np.ones(len(y), bool)), ("matched", mask)]:
        r = res.setdefault(sub, {})
        for name, cols in [("length", ["len_words"]), ("answer_only", ANS), ("knowledge_grounded", KG)]:
            r[name] = float(roc_auc_score(y[m], cross_fit(F0[cols].values[m], y[m], g[m])))
        for t in models:
            rd = lambda c: [json.loads(l) for l in open(R / f"{t}__binary__{c}__both__s0.jsonl")]
            F = F0.copy()
            F["lk"] = logit(np.array([x["p_halluc"] for x in rd("K")]))
            F["l0"] = logit(np.array([x["p_halluc"] for x in rd("noK")]))
            F["kappa"] = F.lk - F.l0
            pv = F.lk.values[m]
            kcs = cross_fit(F[LLM].values[m], y[m], g[m])
            kgl = cross_fit(F[KG + LLM].values[m], y[m], g[m])
            allf = cross_fit(F[ANS + KG + LLM].values[m], y[m], g[m])
            r[t] = dict(pv=float(roc_auc_score(y[m], pv)), pv_kcs=float(roc_auc_score(y[m], kcs)),
                        kg_pv_kcs=float(roc_auc_score(y[m], kgl)), all=float(roc_auc_score(y[m], allf)),
                        ci_kcs_gain=boot_diff(y[m], kcs, pv, g[m]), ci_kg_gain=boot_diff(y[m], kgl, pv, g[m]))
    json.dump(res, open(R / "artifact_analysis.json", "w"), indent=1)
    print(json.dumps(res, indent=1))
    if a.paper:
        f = lambda x: f"{x:.3f}"
        L = [r"\begin{table}[t]\centering\small",
             r"\caption{Shortcut audit: cross-fitted AUROC on the 1k split (balanced protocol) and on its length-matched "
             r"subset (%d of %d judgements). Hallucinated answers average %.1f words, factual ones %.1f.}" %
             (res["n_matched"], res["n_full"], res["mean_words"]["hallucinated"], res["mean_words"]["factual"]),
             r"\label{tab:artifact}\setlength{\tabcolsep}{4pt}",
             r"\begin{tabular}{lcc}\toprule Scores & Full & Length-matched\\\midrule",
             f"Answer length only & {f(res['full']['length'])} & {f(res['matched']['length'])}\\\\",
             f"Answer-only features (no $k$) & {f(res['full']['answer_only'])} & {f(res['matched']['answer_only'])}\\\\",
             f"Knowledge-grounded features & {f(res['full']['knowledge_grounded'])} & {f(res['matched']['knowledge_grounded'])}\\\\\\midrule"]
        for t in models:
            s = t.replace("-Instruct", "")
            for key, nm in [("pv", "PV"), ("pv_kcs", "PV+KCS"), ("kg_pv_kcs", "PV+KCS+KG"), ("all", "All features")]:
                L.append(f"{s}: {nm} & {f(res['full'][t][key])} & {f(res['matched'][t][key])}\\\\")
            L.append(r"\midrule")
        L[-1] = r"\bottomrule\end{tabular}\end{table}"
        (Path(a.paper) / "tables" / "artifact.tex").write_text("\n".join(L))


if __name__ == "__main__":
    main()
