"""Build the LaTeX tables of the paper from results/ (and reference/ for the paper's numbers).

Cells whose experiment has not been run yet are printed as '--' and listed in
paper/tables/PENDING.txt, so the paper never shows a number that was not measured.

    python scripts/make_tables.py --results ../results/cpu_small --paper ../paper
"""
import argparse
import glob
import json
import os
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
REF = HERE.parent.parent / "reference"
PENDING = []


def fmt(x, nd=3):
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return "--"
    return f"{x:.{nd}f}"


def load_metrics(res_dir):
    p = Path(res_dir) / "metrics.csv"
    if not p.exists():
        return pd.DataFrame()
    df = pd.read_csv(p)
    return df.drop_duplicates(subset=["model", "knowledge", "mode", "protocol", "seed", "scorer"], keep="last")


def main_table(df, models):
    ref = pd.read_csv(REF / "table2_main.csv").set_index("model")
    lines = [r"\begin{table*}[t]\centering\small",
             r"\caption{Reproduction of MedHallu Table~2 on the 1k \texttt{pqa\_labeled} split (F1 / precision with "
             r"\emph{hallucinated} as the positive class). ``Reported'' rows are copied from the paper (10k samples). "
             r"``Official'' uses the released scorer; ``Corrected'' uses our parser. Balanced protocol: both answers of every question are judged.}",
             r"\label{tab:main}\setlength{\tabcolsep}{4pt}",
             r"\begin{tabular}{ll|ccccc|ccccc}\toprule",
             r" & & \multicolumn{5}{c|}{Without knowledge} & \multicolumn{5}{c}{With knowledge}\\",
             r"Model & Source & F1 & P & Easy & Med & Hard & F1 & P & Easy & Med & Hard\\\midrule"]
    for m in models:
        short = m.split("/")[-1]
        if short in ref.index:
            r = ref.loc[short]
            lines.append(f"{short} & Reported & " + " & ".join(fmt(r[c]) for c in
                         ["nok_f1", "nok_p", "nok_easy", "nok_med", "nok_hard"]) + " & " +
                         " & ".join(fmt(r[c]) for c in ["k_f1", "k_p", "k_easy", "k_med", "k_hard"]) + r"\\")
        for j, (scorer, name) in enumerate([("text/official", "Official"), ("text/robust", "Corrected")]):
            cells = []
            for k in (False, True):
                sub = df[(df.model == m) & (df.knowledge == k) & (df["mode"] == "binary") & (df.scorer == scorer)] \
                    if len(df) else pd.DataFrame()
                if len(sub):
                    r = sub.mean(numeric_only=True)
                    cells += [fmt(r[c]) for c in ["f1", "precision", "easy_f1", "medium_f1", "hard_f1"]]
                else:
                    cells += ["--"] * 5
                    PENDING.append(f"main: {m} {scorer} K={k}")
            first = j == 0 and short not in ref.index
            lines.append(f"{short if first else ''} & {name} & " + " & ".join(cells) + r"\\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule\end{tabular}\end{table*}"
    return "\n".join(lines)


def evicon_table(res_dir, models):
    rows = [("Text verdict, released scorer", "text_official_K"), ("Text verdict, corrected parser", "text_robust_K"),
            ("PV (with knowledge), $t{=}0.5$", "PV_K@0.5"), ("PV, CV threshold", "PV_K@cv-threshold"),
            ("KCS, $\\beta{=}1$", "KCS_beta1.0@0.5"), ("KCS, CV $\\beta$ + threshold", "KCS_cvbeta@cv-threshold"),
            ("EviCon-L: PV+KCS features", "EviCon-L (PV+KCS)@cv-threshold"),
            ("EviCon-L: evidence features only", "EviCon-L (EGF only)@cv-threshold"),
            ("EviCon-L: full", "EviCon-L (full)@cv-threshold")]
    auroc_key = {"PV_K@0.5": "PV_K@0.5", "KCS_beta1.0@0.5": "KCS_beta1.0@0.5",
                 "EviCon-L (full)@cv-threshold": "EviCon-L (full)", "EviCon-L (PV+KCS)@cv-threshold": "EviCon-L (PV+KCS)",
                 "EviCon-L (EGF only)@cv-threshold": "EviCon-L (EGF only)", "KCS_cvbeta@cv-threshold": "KCS_cvbeta_scores"}
    hdr = " & ".join(f"\\multicolumn{{3}}{{c}}{{{m.split('/')[-1].replace('-Instruct', '')}}}" for m in models)
    lines = [r"\begin{table*}[t]\centering\small",
             r"\caption{Detection with knowledge on the 1k split (balanced protocol). F1 overall / F1 on hard items / AUROC. "
             r"Fusion models and thresholds are cross-fitted with 5 folds grouped by question.}",
             r"\label{tab:evicon}\setlength{\tabcolsep}{4pt}",
             r"\begin{tabular}{l|" + "ccc|" * (len(models) - 1) + "ccc}\\toprule",
             f"Method & {hdr}\\\\",
             "& " + " & ".join(["F1 & Hard & AUROC"] * len(models)) + r"\\\midrule"]
    data = {}
    for m in models:
        p = Path(res_dir) / f"evicon_{m.split('/')[-1]}.json"
        data[m] = json.load(open(p)) if p.exists() else None
    for name, key in rows:
        cells = []
        for m in models:
            r = data[m]
            if r is None or key not in r:
                cells += ["--"] * 3
                PENDING.append(f"evicon: {m} {key}")
                continue
            a = r.get(auroc_key.get(key, ""), {}).get("auroc") if key in auroc_key else None
            cells += [fmt(r[key]["f1"]), fmt(r[key]["hard_f1"]), fmt(a)]
        lines.append(f"{name} & " + " & ".join(cells) + r"\\")
    lines.append(r"\bottomrule\end{tabular}\end{table*}")
    return "\n".join(lines)


def notsure_table(res_dir, models):
    lines = [r"\begin{table}[t]\centering\small",
             r"\caption{Abstention with knowledge. Prompted ``not sure'' scored by the released and the corrected parser, "
             r"versus conformal abstention on EviCon-L ($\alpha$ = target selective error, $\delta{=}0.1$). "
             r"Resp.\ = fraction answered; Err.\ = error among answered.}",
             r"\label{tab:notsure}\setlength{\tabcolsep}{3pt}",
             r"\begin{tabular}{llccc}\toprule Model & Method & F1 & Resp. & Err.\\\midrule"]
    for m in models:
        p = Path(res_dir) / f"evicon_{m.split('/')[-1]}.json"
        r = json.load(open(p)) if p.exists() else None
        short = m.split("/")[-1].replace("-Instruct", "")
        entries = [("Prompted, released", "prompted_notsure_K_official"), ("Prompted, corrected", "prompted_notsure_K_robust")]
        entries += [(f"Conformal $\\alpha{{=}}{a}$", ("conformal", f"alpha={a}")) for a in (0.05, 0.1, 0.15)]
        for i, (name, key) in enumerate(entries):
            v = None
            if r is not None:
                v = r.get(key[0], {}).get(key[1]) if isinstance(key, tuple) else r.get(key)
            if v is None:
                PENDING.append(f"notsure: {m} {name}")
                cells = ["--"] * 3
            else:
                err = v.get("selective_error")
                if err is None and v.get("acc") is not None:
                    err = 1 - v["acc"]
                cells = [fmt(v["f1"]), fmt(v["response_rate"], 2), fmt(err)]
            lines.append(f"{short if i == 0 else ''} & {name} & " + " & ".join(cells) + r"\\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule\end{tabular}\end{table}"
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(HERE.parent.parent / "results" / "cpu_small"))
    ap.add_argument("--paper", default=str(HERE.parent.parent / "paper"))
    ap.add_argument("--models", nargs="+", default=["Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct",
                                                    "Qwen/Qwen2.5-3B-Instruct"])
    a = ap.parse_args()
    out = Path(a.paper) / "tables"
    out.mkdir(parents=True, exist_ok=True)
    df = load_metrics(a.results)
    (out / "main.tex").write_text(main_table(df, a.models))
    (out / "evicon.tex").write_text(evicon_table(a.results, a.models))
    (out / "notsure.tex").write_text(notsure_table(a.results, a.models))
    (out / "PENDING.txt").write_text("\n".join(PENDING) + "\n")
    print(f"tables written to {out}; {len(PENDING)} pending cells")
