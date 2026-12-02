"""Build every table of the paper from the saved runs, with 95% bootstrap confidence intervals.

Reads only files written by the notebook (nothing is re-run), so it is CPU-only and deterministic.
Every comparison between original / neutral / swapped is PAIRED: only questions accepted in both
rewritten sets are used, and the bootstrap resamples questions (both answers of a question move
together), so a CI on a difference is a CI on the paired difference.

    python -m medhallu_repro.stylecf.final_tables --res results_10k --data data/medhallu_all_10k.csv \
        --csv neutral=stylecf_data/medhallu_neutral__X.csv --csv swapped=stylecf_data/medhallu_swapped__X.csv \
        --out results_10k/tables

Writes <out>/T*.csv, <out>/T*.tex, <out>/summary.json and <out>/README.md.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..evicon.scores import logit
from .audit import _source_map

VARIANTS = ("orig", "neutral", "swapped")
PAPER_NAMES = {  # our run tag -> name in the paper's Table 2
    "Qwen2.5-14B-Instruct": "Qwen2.5-14B-Instruct", "gemma-2-9b-it": "Gemma-2-9b-it",
    "Llama-3.1-8B-Instruct": "Llama-3.1-8B-Instruct", "DeepSeek-R1-Distill-Llama-8B": "DeepSeek-R1-Distill-Llama-8B",
    "Qwen2.5-7B-Instruct": "Qwen2.5-7B-Instruct", "Qwen2.5-3B-Instruct": "Qwen2.5-3B-Instruct",
    "Llama-3.2-3B-Instruct": "Llama-3.2-3B-Instruct", "gemma-2-2b-it": "Gemma-2-2b-it",
    "Llama3-OpenBioLLM-8B": "OpenBioLLM-Llama3-8B", "BioMistral-7B": "BioMistral-7B",
    "Llama-3.1-8B-UltraMedical": "Llama-3.1-8B-UltraMedical", "Llama3-Med42-8B": "Llama3-Med42-8B",
    "gpt-4o": "GPT-4o", "gpt-4o-mini": "GPT-4o-mini",
}


# ----------------------------------------------------------------------------- loading
def load_runs(d, suffix):
    out = {}
    for p in sorted(glob.glob(os.path.join(d, f"*__{suffix}.jsonl"))):
        if p.endswith(".partial.jsonl"):
            continue
        out[os.path.basename(p).split("__")[0]] = [json.loads(l) for l in open(p) if l.strip()]
    return out


class Paired:
    """Holds, per variant, labels / question ids of the common questions and the item order."""

    def __init__(self, csvs):
        self.maps = {v: _source_map(c) for v, c in csvs.items()}
        self.common = sorted(set.intersection(*[set(m.values()) for m in self.maps.values()]))
        self.qindex = {q: i for i, q in enumerate(self.common)}

    def align(self, variant, recs, field="p_halluc"):
        """-> (y, s, qidx) restricted to common questions; None if the run has no usable scores."""
        m = self.maps[variant]
        y, s, q = [], [], []
        for r in recs:
            src = m.get(r["id"])
            if src in self.qindex:
                y.append(r["label"]); s.append(r.get(field, np.nan)); q.append(self.qindex[src])
        if not y:
            return None
        return np.array(y), np.array(s, float), np.array(q)


def usable(s):
    return s is not None and np.isfinite(s).all() and np.std(s) > 1e-6


# ----------------------------------------------------------------------------- statistics
def _auc(y, s):
    return float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else np.nan


class Bootstrap:
    """Paired bootstrap over questions, shared by every method so CIs on differences are paired."""

    def __init__(self, n_q, n_boot=1000, seed=0):
        rng = np.random.default_rng(seed)
        self.draws = [rng.integers(0, n_q, n_q) for _ in range(n_boot)]

    def resample(self, q):
        """For each draw, the item indices (with multiplicity) of the drawn questions."""
        order = np.argsort(q, kind="stable")
        qs = q[order]
        starts = np.searchsorted(qs, np.arange(qs.max() + 2))
        out = []
        for d in self.draws:
            counts = np.bincount(d, minlength=len(starts) - 1)
            idx = [np.repeat(order[starts[k]:starts[k + 1]], c) for k, c in enumerate(counts[:len(starts) - 1]) if c]
            out.append(np.concatenate(idx))
        return out

    def aucs(self, y, s, q):
        return np.array([_auc(y[i], s[i]) for i in self.resample(q)])


def ci(a):
    a = a[np.isfinite(a)]
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))] if len(a) else [np.nan, np.nan]


def fmt(x, c=None):
    if x is None or not np.isfinite(x):
        return "-"
    return f"{x:.3f}" if c is None else f"{x:.3f} [{c[0]:.3f}, {c[1]:.3f}]"


def robustness_row(name, aligned, boot):
    """aligned: {variant: (y, s, q)}. AUROC per variant with CI and paired drops with CI."""
    row, boots = {"method": name}, {}
    for v in VARIANTS:
        if v not in aligned:
            continue
        y, s, q = aligned[v]
        row[f"{v}_auroc"] = _auc(y, s)
        boots[v] = boot.aucs(y, s, q)
        row[f"{v}_ci"] = ci(boots[v])
    for a, b in (("orig", "neutral"), ("neutral", "swapped"), ("orig", "swapped")):
        if a in boots and b in boots:
            row[f"drop_{a}_{b}"] = row[f"{a}_auroc"] - row[f"{b}_auroc"]
            row[f"drop_{a}_{b}_ci"] = ci(boots[a] - boots[b])
    return row, boots


# ----------------------------------------------------------------------------- RICE+
def rice_features(recs):
    X = []
    for r in recs:
        lk = logit(np.atleast_1d(np.asarray(r.get("p_claim_k") or [0.5], float)))
        l0 = logit(np.atleast_1d(np.asarray(r.get("p_claim_0") or [0.5], float)))
        if len(l0) != len(lk):
            l0 = np.resize(l0, len(lk))
        X.append([lk.max(), lk.mean(), l0.max(), (lk - l0).max(), (lk - l0).mean(), len(lk), float(logit(r["p_irrelevant"]))])
    return np.array(X)


def rice_plus(paired, rice, normdirect, n_splits=5, seed=0):
    """Cross-fitted fusion trained ONLY on neutral items of the training questions, applied to every
    variant of the held-out questions. Returns {variant: (y, s, q)}."""
    data = {}
    for v in VARIANTS:
        m = paired.maps[v]
        keep = [i for i, r in enumerate(rice[v]) if m.get(r["id"]) in paired.qindex]
        X = rice_features([rice[v][i] for i in keep])
        if normdirect is not None:
            # both answers of a question share the same id, so the key must include the label
            nd = {(r["id"], r["label"]): r["p_halluc"] for r in normdirect[v]}
            X = np.c_[X, logit([nd[(rice[v][i]["id"], rice[v][i]["label"])] for i in keep])]
        y = np.array([rice[v][i]["label"] for i in keep])
        q = np.array([paired.qindex[m[rice[v][i]["id"]]] for i in keep])
        data[v] = (X, y, q)
    out = {v: np.full(len(data[v][1]), np.nan) for v in VARIANTS}
    qs = np.arange(len(paired.common))
    for tr_q, te_q in GroupKFold(n_splits=n_splits).split(qs, groups=qs):
        tr_q, te_q = set(tr_q), set(te_q)
        Xn, yn, qn = data["neutral"]
        mtr = np.array([x in tr_q for x in qn])
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)).fit(Xn[mtr], yn[mtr])
        for v in VARIANTS:
            X, y, q = data[v]
            mte = np.array([x in te_q for x in q])
            if mte.any():
                out[v][mte] = clf.predict_proba(X[mte])[:, 1]
    return {v: (data[v][1], out[v], data[v][2]) for v in VARIANTS}


# ----------------------------------------------------------------------------- tables
def write(df, out, name, caption):
    df.to_csv(out / f"{name}.csv", index=False)
    cols = list(df.columns)
    lines = ["\\begin{table}[t]", "\\centering\\small", f"\\caption{{{caption}}}", f"\\label{{tab:{name}}}",
             "\\begin{tabular}{" + "l" * len(cols) + "}", "\\toprule",
             " & ".join(str(c).replace("_", "\\_") for c in cols) + " \\\\", "\\midrule"]
    for _, r in df.iterrows():
        lines.append(" & ".join(str(x).replace("_", "\\_").replace("#", "\\#").replace("%", "\\%").replace("±", "$\\pm$") for x in r.values) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    (out / f"{name}.tex").write_text("\n".join(lines) + "\n")


def table_reproduction(res, paper_csv):
    p = Path(res) / "paper_protocol" / "metrics.csv"
    if not p.exists():
        return None
    m = pd.read_csv(p)
    m = m[(m["mode"] == "binary") & (m.protocol == "random")]
    ref = pd.read_csv(paper_csv).set_index("model")
    rows = []
    for tag, pname in PAPER_NAMES.items():
        sub = m[m.model.str.split("/").str[-1] == tag]
        if sub.empty or pname not in ref.index:
            continue
        get = lambda k, sc: sub[(sub.knowledge == k) & (sub.scorer == sc)]["f1"].mean()
        rows.append(dict(model=tag, paper_f1_noK=ref.loc[pname, "nok_f1"], ours_f1_noK=round(get(False, "text/official"), 3),
                         paper_f1_K=ref.loc[pname, "k_f1"], ours_f1_K=round(get(True, "text/official"), 3),
                         ours_f1_K_corrected_scorer=round(get(True, "text/robust"), 3)))
    df = pd.DataFrame(rows)
    stats = {}
    if len(df):
        from scipy.stats import spearmanr
        ok = ~df.model.isin(["DeepSeek-R1-Distill-Llama-8B", "Llama3-OpenBioLLM-8B"])
        for k in ("K", "noK"):
            d = df[f"ours_f1_{k}"] - df[f"paper_f1_{k}"]
            stats[k] = dict(mae_all=float(d.abs().mean()), mae_excl_scorer_defect=float(d[ok].abs().mean()),
                            mean_diff=float(d[ok].mean()),
                            spearman_excl=float(spearmanr(df.loc[ok, f"paper_f1_{k}"], df.loc[ok, f"ours_f1_{k}"]).statistic))
    return df, stats


def table_shortcut(res):
    rows = []
    for v in VARIANTS:
        p = Path(res) / f"shortcut_{v}.json"
        if not p.exists():
            continue
        d = json.load(open(p))
        row = dict(dataset=v, n_pairs=d["n_pairs"])
        for k in ("tfidf", "lexicon", "length"):
            if k in d:
                row[f"{k}_auroc"] = fmt(d[k]["auroc"], d[k].get("ci"))
                if "transfer_auroc" in d[k]:
                    row[f"{k}_trained_on_orig"] = fmt(d[k]["transfer_auroc"])
        rows.append(row)
    return pd.DataFrame(rows) if rows else None


def table_finetune(res):
    rows = []
    for kt in ("K", "noK"):
        reps = [json.load(open(p)) for p in sorted(glob.glob(f"{res}/finetune/s*/finetune_{kt}.json"))]
        runs = [(name.rsplit("_s", 1)[0], r) for rep in reps for name, r in rep["runs"].items()]
        for train in ("orig", "augmented_neutral", "augmented"):
            rs = [r for t, r in runs if t == train]
            if not rs:
                continue
            row = dict(knowledge=kt, trained_on=train, seeds=len(rs),
                       collapsed=sum(any(v.get("collapsed") for k, v in r.items() if not k.startswith("_")) for r in rs),
                       model=",".join(sorted({r.get("_model", "?").split("/")[-1] for r in rs})))
            for v in VARIANTS:
                a = [r[v]["auroc"] for r in rs if v in r]
                if a:
                    row[f"test_{v}"] = f"{np.mean(a):.3f} ± {np.std(a):.3f}"
            rows.append(row)
    return pd.DataFrame(rows) if rows else None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", required=True)
    ap.add_argument("--data", required=True, help="original 10k csv")
    ap.add_argument("--csv", action="append", required=True, help="neutral=... and swapped=...")
    ap.add_argument("--paper-table", default=str(Path(__file__).resolve().parents[2] / "configs" / "paper_table2.csv"))
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    res, out = Path(args.res), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    csvs = dict(orig=args.data, **dict(s.split("=", 1) for s in args.csv))
    paired = Paired(csvs)
    boot = Bootstrap(len(paired.common), args.n_boot)
    summary = dict(n_common_questions=len(paired.common), notes=[])
    print("paired questions:", len(paired.common), flush=True)

    # T1 reproduction
    r = table_reproduction(res, args.paper_table)
    if r:
        write(r[0], out, "T1_reproduction", "Reproduction of MedHallu Table 2 on 10k (paper protocol, binary, F1).")
        summary["reproduction"] = r[1]
    # T2 shortcut
    t = table_shortcut(res)
    if t is not None:
        write(t, out, "T2_shortcut", "Answer-only shortcut detectors (AUROC, 95\\% CI).")
    # T3 robustness of direct prompting
    main_rows, main_boots = [], {}
    for k in ("K", "noK"):
        runs = {v: load_runs(res / "detect" / v, f"binary__{k}__both__s0") for v in VARIANTS}
        for model in sorted(runs["orig"]):
            al = {v: paired.align(v, runs[v][model]) for v in VARIANTS if model in runs[v]}
            if len(al) < 3 or not all(usable(a[1]) for a in al.values()):
                summary["notes"].append(f"{model} {k}: no usable label probabilities, left out of T3")
                continue
            row, b = robustness_row(model, al, boot)
            row["knowledge"] = k
            main_rows.append(row)
            main_boots[(k, model)] = b
    rows = []
    for k in ("K", "noK"):
        sel = [r for r in main_rows if r["knowledge"] == k]
        for r in sel:
            rows.append(dict(knowledge=k, model=r["method"], orig=fmt(r["orig_auroc"], r["orig_ci"]),
                             neutral=fmt(r["neutral_auroc"], r["neutral_ci"]), swapped=fmt(r["swapped_auroc"], r["swapped_ci"]),
                             drop_neutral_to_swapped=fmt(r["drop_neutral_swapped"], r["drop_neutral_swapped_ci"])))
        if sel:  # mean over models, CI from the same bootstrap draws (paired across models too)
            bs = [main_boots[(k, r["method"])] for r in sel]
            mean = {v: np.mean([b[v] for b in bs], 0) for v in VARIANTS}
            pt = {v: np.mean([r[f"{v}_auroc"] for r in sel]) for v in VARIANTS}
            rows.append(dict(knowledge=k, model=f"MEAN ({len(sel)} models)", orig=fmt(pt["orig"], ci(mean["orig"])),
                             neutral=fmt(pt["neutral"], ci(mean["neutral"])), swapped=fmt(pt["swapped"], ci(mean["swapped"])),
                             drop_neutral_to_swapped=fmt(pt["neutral"] - pt["swapped"], ci(mean["neutral"] - mean["swapped"]))))
            from scipy.stats import spearmanr
            summary[f"mean_auroc_{k}"] = pt
            summary[f"rank_spearman_orig_vs_swapped_{k}"] = float(
                spearmanr([r["orig_auroc"] for r in sel], [r["swapped_auroc"] for r in sel]).statistic)
    if rows:
        write(pd.DataFrame(rows), out, "T3_robustness", "Detection AUROC on original, neutral and swapped data "
              f"(paired, {len(paired.common)} questions, 95\\% bootstrap CI).")
    # T4 RICE family
    rows = []
    rice = {s: {v: load_runs(res / "rice" / v, f"{s}__K__both__s0") for v in VARIANTS}
            for s in ("rice", "rice-nonorm", "rice-nodecomp", "ricenorm")}
    direct = {v: load_runs(res / "detect" / v, "binary__K__both__s0") for v in VARIANTS}
    for judge in sorted(rice["rice"]["orig"]):
        cands = {"direct prompting": direct, "RICE": rice["rice"], "RICE w/o normalisation": rice["rice-nonorm"],
                 "RICE w/o decomposition": rice["rice-nodecomp"], "normalised direct": rice["ricenorm"]}
        for name, src in cands.items():
            al = {v: paired.align(v, src[v][judge]) for v in VARIANTS if judge in src[v]}
            al = {v: a for v, a in al.items() if a is not None and usable(a[1])}
            if not al:
                continue
            r, _ = robustness_row(name, al, boot)
            rows.append(dict(judge=judge, method=name, **{v: fmt(r.get(f"{v}_auroc"), r.get(f"{v}_ci")) for v in VARIANTS},
                             drop_orig_to_swapped=fmt(r.get("drop_orig_swapped"), r.get("drop_orig_swapped_ci"))))
        if all(judge in rice["rice"][v] for v in VARIANTS):
            nd = rice["ricenorm"] if all(judge in rice["ricenorm"][v] for v in VARIANTS) else None
            al = rice_plus(paired, {v: rice["rice"][v][judge] for v in VARIANTS},
                           {v: nd[v][judge] for v in VARIANTS} if nd else None)
            r, _ = robustness_row("RICE+", al, boot)
            rows.append(dict(judge=judge, method="RICE+ (fusion trained on neutral only)" + ("" if nd else " [no normalised direct]"),
                             **{v: fmt(r.get(f"{v}_auroc"), r.get(f"{v}_ci")) for v in VARIANTS},
                             drop_orig_to_swapped=fmt(r.get("drop_orig_swapped"), r.get("drop_orig_swapped_ci"))))
    if rows:
        write(pd.DataFrame(rows), out, "T4_rice", "RICE and ablations with knowledge (paired AUROC, 95\\% CI).")
    # T5 fine-tuning
    t = table_finetune(res)
    if t is not None:
        write(t, out, "T5_finetune", "Fine-tuned detector: AUROC (mean ± sd over seeds) by training set (orig; orig+neutral; orig+neutral+swapped) and test register.")
    # T6 difficulty and reliance
    p = res / "reliance_orig_K.json"
    if p.exists():
        rel = json.load(open(p))
        summary["irt_vs_paper_difficulty"] = rel.get("irt", {}).get("vs_paper_label")
        rows = [dict(model=m, auroc=fmt(d.get("auroc")), auroc_style_congruent=fmt(d.get("auroc_congruent")),
                     auroc_style_incongruent=fmt(d.get("auroc_incongruent")), spearman_with_shortcut=fmt(d.get("spearman_with_shortcut")))
                for m, d in rel["models"].items() if d.get("auroc") is not None]
        write(pd.DataFrame(rows), out, "T6_reliance", "Style reliance on the original data (with knowledge).")
    # T7 acceptance of the rewrites
    rep = glob.glob(str(Path(csvs["neutral"]).parent / "report_gate_v2.json"))
    if rep:
        d = json.load(open(rep[0]))
        rows = [dict(dataset=os.path.basename(k), n_in=v["n_in"], accepted=v["n_accepted"],
                     rate=f"{v['n_accepted'] / v['n_in']:.1%}") for k, v in d.items()]
        write(pd.DataFrame(rows), out, "T7_acceptance", "Rewrites accepted by the meaning-preservation gate (v2).")
    json.dump(summary, open(out / "summary.json", "w"), indent=1, default=float)
    md = ["# Paper tables", "", f"Paired questions: {len(paired.common)}", ""]
    for f in sorted(out.glob("T*.csv")):
        md += [f"## {f.stem}", "", pd.read_csv(f).to_markdown(index=False), ""]
    if summary["notes"]:
        md += ["## Notes", ""] + [f"- {n}" for n in summary["notes"]]
    (out / "README.md").write_text("\n".join(md))
    print((out / "README.md").read_text())
    return summary


if __name__ == "__main__":
    main()
