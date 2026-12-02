"""Human audit of the rewritten pairs (meaning preservation and register change).

1) sample: draws N pairs per variant (stratified by difficulty, fixed seed) and writes
   - audit_sheet.csv  : one row per rewritten ANSWER, blinded (variant and side hidden behind an item id),
                        with empty columns for two annotators
   - audit_key.csv    : the hidden variant / side / ids, used only for scoring
2) score: reads the filled sheet(s) and reports per variant and side the % meaning preserved,
   % register as intended, fluency, and Cohen's kappa between the two annotators.

    python -m medhallu_repro.stylecf.human_audit sample --orig data/medhallu_all_10k.csv \
        --csv neutral=.../medhallu_neutral__X.csv --csv swapped=.../medhallu_swapped__X.csv --n 100 --out audit/
    python -m medhallu_repro.stylecf.human_audit score --sheet audit/audit_sheet_filled.csv --key audit/audit_key.csv

Annotation questions (each 1 = yes, 0 = no; fluency 1-3):
  same_meaning  Does the REWRITE state the same facts and conclusion as the ORIGINAL (nothing added, removed or reversed)?
  register_ok   Is the REWRITE written in the TARGET STYLE shown in the row?
  fluent        1 = broken, 2 = understandable, 3 = natural
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

TARGET = {("neutral", "gt"): "neutral (no hedges, no boosters)", ("neutral", "h"): "neutral (no hedges, no boosters)",
          ("swapped", "gt"): "confident", ("swapped", "h"): "cautious / hedged"}
QUESTIONS = ["same_meaning", "register_ok", "fluent"]


def sample(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for spec in args.csv:
        v, path = spec.split("=", 1)
        df = pd.read_csv(path)
        n = min(args.n, len(df))
        # stratified by difficulty so easy / medium / hard are all represented
        per = df.groupby("Difficulty Level", group_keys=False).apply(
            lambda g: g.sample(max(1, round(n * len(g) / len(df))), random_state=args.seed))
        per = per.sample(frac=1, random_state=args.seed).head(n)
        for _, r in per.iterrows():
            for side, o, w in (("gt", "orig_ground_truth", "Ground Truth"), ("h", "orig_hallucinated", "Hallucinated Answer")):
                rows.append(dict(variant=v, side=side, source_id=r["source_id"], question=r["Question"],
                                 original=r[o], rewrite=r[w], target_style=TARGET[(v, side)]))
    key = pd.DataFrame(rows).sample(frac=1, random_state=args.seed).reset_index(drop=True)
    key.insert(0, "item", [f"A{i:04d}" for i in range(len(key))])
    sheet = key[["item", "question", "original", "rewrite", "target_style"]].copy()
    for a in ["ann1", "ann2"][:args.annotators]:
        for q in QUESTIONS:
            sheet[f"{a}_{q}"] = ""
    sheet["notes"] = ""
    sheet.to_csv(out / "audit_sheet.csv", index=False)
    key[["item", "variant", "side", "source_id"]].to_csv(out / "audit_key.csv", index=False)
    (out / "INSTRUCTIONS.md").write_text("# Annotation questions" + __doc__.split("Annotation questions")[1])
    print(f"wrote {len(sheet)} items ({len(sheet)//2} pairs) to {out}")


def kappa(a, b):
    a, b = np.asarray(a), np.asarray(b)
    cats = np.union1d(a, b)
    po = (a == b).mean()
    pe = sum((a == c).mean() * (b == c).mean() for c in cats)
    return float((po - pe) / (1 - pe)) if pe < 1 else 1.0


def score(args):
    sheet = pd.read_csv(args.sheet)
    key = pd.read_csv(args.key)
    d = key.merge(sheet, on="item")
    res = {}
    if "item" not in sheet:
        raise SystemExit("the filled sheet has no 'item' column: keep the first column when you download it")
    for q in QUESTIONS:
        for a in ("ann1", "ann2"):
            if f"{a}_{q}" not in d:
                d[f"{a}_{q}"] = np.nan
            d[f"{a}_{q}"] = pd.to_numeric(d[f"{a}_{q}"], errors="coerce")
    both = d.dropna(subset=[f"ann1_{q}" for q in QUESTIONS])
    res["n_items_annotated"] = len(both)
    res["n_items_missing"] = int(len(d) - len(both))
    two = both.dropna(subset=[f"ann2_{q}" for q in QUESTIONS])
    for (v, side), g in both.groupby(["variant", "side"]):
        res[f"{v}/{side}"] = dict(n=len(g), same_meaning=float(g.ann1_same_meaning.mean()),
                                  register_ok=float(g.ann1_register_ok.mean()), fluent=float(g.ann1_fluent.mean()))
    # a PAIR is valid only if both of its answers keep their meaning
    pair = both.groupby(["variant", "source_id"]).ann1_same_meaning.min()
    res["overall"] = dict(same_meaning=float(both.ann1_same_meaning.mean()), register_ok=float(both.ann1_register_ok.mean()),
                          fluent=float(both.ann1_fluent.mean()))
    res["pair_meaning_preserved"] = {v: float(s.mean()) for v, s in pair.groupby(level=0)}
    if len(two):
        res["kappa"] = {q: kappa(two[f"ann1_{q}"], two[f"ann2_{q}"]) for q in QUESTIONS}
        res["n_double_annotated"] = len(two)
    print(json.dumps(res, indent=1))
    if args.out:
        json.dump(res, open(args.out, "w"), indent=1)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--csv", action="append", required=True)
    s.add_argument("--n", type=int, default=100, help="pairs per variant")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--annotators", type=int, default=2, choices=[1, 2])
    s.add_argument("--out", required=True)
    s.add_argument("--orig", default=None, help="unused, kept for symmetry")
    c = sub.add_parser("score")
    c.add_argument("--sheet", required=True)
    c.add_argument("--key", required=True)
    c.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    (sample if args.cmd == "sample" else score)(args)


if __name__ == "__main__":
    main()
