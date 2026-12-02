"""LaTeX tables for the GPU runs (12 open models, 1k split).

    python scripts/make_gpu_tables.py --results ../results/gpu_pqa_labeled --paper ../paper
"""
import argparse
import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
REF = HERE.parent.parent / "reference"
ORDER = [("Qwen2.5-3B-Instruct", "Qwen2.5-3B", "G"), ("Llama-3.2-3B-Instruct", "Llama-3.2-3B", "G"),
         ("gemma-2-2b-it", "Gemma-2-2B", "G"), ("Qwen2.5-7B-Instruct", "Qwen2.5-7B", "G"),
         ("Llama-3.1-8B-Instruct", "Llama-3.1-8B", "G"), ("DeepSeek-R1-Distill-Llama-8B", "R1-Distill-8B", "G"),
         ("gemma-2-9b-it", "Gemma-2-9B", "G"), ("Qwen2.5-14B-Instruct", "Qwen2.5-14B", "G"),
         ("BioMistral-7B", "BioMistral-7B", "M"), ("Llama3-OpenBioLLM-8B", "OpenBioLLM-8B", "M"),
         ("Llama-3.1-8B-UltraMedical", "UltraMedical-8B", "M"), ("Llama3-Med42-8B", "Med42-8B", "M")]
ALIAS = {"llama3-openbiollm-8b": "openbiollm-llama3-8b"}
f3 = lambda x: "--" if x is None or pd.isna(x) else f"{x:.3f}"
f1 = lambda x: "--" if x is None or pd.isna(x) else f"{100 * x:.1f}"


def ref_row(table, short):
    t = pd.read_csv(REF / table)
    t["key"] = t.model.str.lower()
    r = t[t.key == ALIAS.get(short.lower(), short.lower())]
    return r.iloc[0] if len(r) else None


def get(df, short, mode, k, scorer, col):
    r = df[df.model.str.endswith(short) & (df["mode"] == mode) & (df.knowledge == k) & (df.scorer == scorer)]
    return r[col].iloc[0] if len(r) else None


def main_table(df):
    L = [r"\begin{table*}[t]\centering\small",
         r"\caption{Reproduction of MedHallu Table~2 (binary detection, F1 with \emph{hallucinated} as positive class). "
         r"Ours: 1k \texttt{pqa\_labeled} split, paper protocol (one random answer per question, sampled text, seed 0), "
         r"vLLM bf16 on one A100. Rep.: reported on 10k. Off./Cor.: released vs.\ corrected scorer. Inv.: share of "
         r"with-knowledge responses the corrected parser cannot read.}",
         r"\label{tab:main}\setlength{\tabcolsep}{4pt}",
         r"\begin{tabular}{l|ccc|ccc|cc|c}\toprule",
         r" & \multicolumn{3}{c|}{Without knowledge} & \multicolumn{3}{c|}{With knowledge} & \multicolumn{2}{c|}{Hard, with $k$} & \\",
         r"Model & Off. & Cor. & Rep. & Off. & Cor. & Rep. & Cor. & Rep. & Inv.\\\midrule"]
    prev = "G"
    for short, name, grp in ORDER:
        if grp != prev:
            L.append(r"\midrule")
            prev = grp
        r = ref_row("table2_main.csv", short)
        c = lambda k, s, col="f1": f3(get(df, short, "binary", k, s, col))
        L.append(f"{name} & {c(False, 'text/official')} & {c(False, 'text/robust')} & {f3(r.nok_f1 if r is not None else None)} & "
                 f"{c(True, 'text/official')} & {c(True, 'text/robust')} & {f3(r.k_f1 if r is not None else None)} & "
                 f"{c(True, 'text/robust', 'hard_f1')} & {f3(r.k_hard if r is not None else None)} & "
                 f"{f1(get(df, short, 'binary', True, 'text/robust', 'invalid_rate'))}\\\\")
    L.append(r"\bottomrule\end{tabular}\end{table*}")
    return "\n".join(L)


def notsure_table(df):
    L = [r"\begin{table}[t]\centering\small",
         r"\caption{``Not sure'' variant, paper protocol: F1 on answered items and response rate (\%), released (Off.) vs.\ "
         r"corrected (Cor.) scorer, against the reported values (MedHallu Tables 4 and 5). Med42 is not in those tables.}",
         r"\label{tab:notsure_repro}\setlength{\tabcolsep}{2.5pt}\footnotesize",
         r"\begin{tabular}{l|ccc|ccc}\toprule",
         r" & \multicolumn{3}{c|}{F1, with $k$} & \multicolumn{3}{c}{Response \%, without $k$}\\",
         r"Model & Off. & Cor. & Rep. & Off. & Cor. & Rep.\\\midrule"]
    for short, name, grp in ORDER:
        r5, r4 = ref_row("table5_notsure_k.csv", short), ref_row("table4_notsure_nok.csv", short)
        g = lambda k, s, col: get(df, short, "notsure", k, s, col)
        L.append(f"{name} & {f1(g(True, 'text/official', 'f1'))} & {f1(g(True, 'text/robust', 'f1'))} & "
                 f"{'--' if r5 is None else f'{r5.f1_ns:.1f}'} & {f1(g(False, 'text/official', 'response_rate'))} & "
                 f"{f1(g(False, 'text/robust', 'response_rate'))} & {'--' if r4 is None else f'{r4.response_pct:.1f}'}\\\\")
    L.append(r"\bottomrule\end{tabular}\end{table}")
    return "\n".join(L)


def artifact_table(aa):
    full, mat = aa["full"], aa["matched"]
    L = [r"\begin{table*}[t]\centering\small",
         r"\caption{Shortcut audit and \evicon{} (AUROC, balanced protocol, 2{,}000 judgements; length-matched subset: "
         r"%d). Feature-only rows use no LLM. PV: label probability with knowledge; +KCS adds the no-knowledge verdict "
         r"and the contrast $\kappa$; +KG adds knowledge-grounded features (\evicon{}-KG); All adds answer-only cues. "
         r"Fusions are cross-fitted with folds grouped by question. CI: 95\%% bootstrap interval (questions resampled) of the "
         r"gain over PV on the matched subset. n/a: the model's first token is not a label, so PV is undefined.}" % aa["n_matched"],
         r"\label{tab:artifact}\setlength{\tabcolsep}{3.5pt}",
         r"\begin{tabular}{l|cccc|cccc|cc}\toprule",
         r" & \multicolumn{4}{c|}{Full set} & \multicolumn{4}{c|}{Length-matched} & \multicolumn{2}{c}{CI of gain (matched)}\\",
         r"Scores & PV & +KCS & +KG & All & PV & +KCS & +KG & All & +KCS & +KG\\\midrule",
         f"Answer length only & \\multicolumn{{4}}{{c|}}{{{f3(full['length'])}}} & \\multicolumn{{4}}{{c|}}{{{f3(mat['length'])}}} & & \\\\",
         f"Answer-only features (no $k$) & \\multicolumn{{4}}{{c|}}{{{f3(full['answer_only'])}}} & \\multicolumn{{4}}{{c|}}{{{f3(mat['answer_only'])}}} & & \\\\",
         f"Knowledge-grounded features & \\multicolumn{{4}}{{c|}}{{{f3(full['knowledge_grounded'])}}} & \\multicolumn{{4}}{{c|}}{{{f3(mat['knowledge_grounded'])}}} & & \\\\\\midrule"]
    ci = lambda c: f"[{c[0]:+.3f}, {c[1]:+.3f}]"
    for short, name, grp in ORDER:
        if short not in full:
            continue
        a, b = full[short], mat[short]
        if abs(a["pv"] - 0.5) < 1e-6 or short in ("Llama3-OpenBioLLM-8B",):
            L.append(f"{name} & \\multicolumn{{10}}{{c}}{{n/a}}\\\\")
            continue
        L.append(f"{name} & {f3(a['pv'])} & {f3(a['pv_kcs'])} & {f3(a['kg_pv_kcs'])} & {f3(a['all'])} & "
                 f"{f3(b['pv'])} & {f3(b['pv_kcs'])} & {f3(b['kg_pv_kcs'])} & {f3(b['all'])} & {ci(b['ci_kcs_gain'])} & {ci(b['ci_kg_gain'])}\\\\")
    L.append(r"\bottomrule\end{tabular}\end{table*}")
    return "\n".join(L)


def abstention_table(res):
    L = [r"\begin{table}[t]\centering\small",
         r"\caption{Abstention with knowledge on held-out questions (balanced protocol): prompted ``not sure'' (corrected "
         r"scorer) vs.\ conformal abstention on \evicon{} ($\alpha{=}0.10$, $\delta{=}0.1$). Resp.: share answered; Err.: "
         r"error among answered.}",
         r"\label{tab:notsure}\setlength{\tabcolsep}{4pt}\footnotesize",
         r"\begin{tabular}{l|cc|cc}\toprule & \multicolumn{2}{c|}{Prompted} & \multicolumn{2}{c}{Conformal}\\",
         r"Model & Resp. & Err. & Resp. & Err.\\\midrule"]
    for short, name, grp in ORDER:
        p = Path(res) / f"evicon_{short}.json"
        if not p.exists():
            continue
        e = json.load(open(p))
        n, c = e["prompted_notsure_K_robust"], e["conformal"]["alpha=0.1"]
        L.append(f"{name} & {n['response_rate']:.2f} & {1 - n['acc']:.3f} & {c['response_rate']:.2f} & {f3(c['selective_error'])}\\\\")
    L.append(r"\bottomrule\end{tabular}\end{table}")
    return "\n".join(L)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--paper", required=True)
    a = ap.parse_args()
    R, out = Path(a.results), Path(a.paper) / "tables"
    out.mkdir(parents=True, exist_ok=True)
    pp = pd.read_csv(R / "paper_protocol" / "metrics.csv")
    (out / "main.tex").write_text(main_table(pp))
    (out / "notsure_repro.tex").write_text(notsure_table(pp))
    (out / "artifact.tex").write_text(artifact_table(json.load(open(R / "both_logprobs" / "artifact_analysis.json"))))
    (out / "notsure.tex").write_text(abstention_table(R / "both_logprobs"))
    print("written", out)
