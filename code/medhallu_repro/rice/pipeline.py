"""Run RICE over MedHallu (original or style-controlled csv) and write per-judgement records in
the same format as `medhallu_repro.detect`, so `stylecf.audit` and `evicon` read them directly.

    python -m medhallu_repro.rice.pipeline --backend vllm --model Qwen/Qwen2.5-14B-Instruct \
        --data-path data/stylecf/medhallu_swapped__Llama-3.3-70B-Instruct.csv --out results/rice/swapped
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from ..backends import make_backend
from ..data import load_medhallu, make_judgements
from ..evicon.scores import logit, sigmoid
from ..metrics import score_metrics
from ..stylecf.rewrite import clean
from . import prompts as P

MAX_CLAIMS = 6


def parse_claims(text: str, fallback: str):
    lines = [re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", l).strip() for l in clean_lines(text)]
    claims = [l for l in lines if len(l.split()) >= 3][:MAX_CLAIMS]
    if not claims:
        claims = [s for s in re.split(r"(?<=[.!?])\s+", fallback) if len(s.split()) >= 3][:MAX_CLAIMS] or [fallback]
    return claims


def clean_lines(text):
    t = re.sub(r"(?s)<think>.*?</think>", "", text)
    return [l for l in t.splitlines() if l.strip() and not l.lower().startswith("claims")]


def aggregate(claim_scores, how="noisy_or"):
    """claim_scores: P(claim not supported). One unsupported claim makes the answer hallucinated."""
    c = np.clip(np.asarray(claim_scores, float), 1e-6, 1 - 1e-6)
    if how == "max":
        return float(c.max())
    if how == "mean":
        return float(c.mean())
    return float(1 - np.prod(1 - c))  # noisy-OR


def rice_score(p_claim_k, p_claim_0, p_irrelevant, beta=0.5, how="max", w_rel=1.0):
    """Training-free answer score. Per claim: evidence-contrastive logit (1+beta) l_K - beta l_0.
    Answer: aggregate over claims, then combine with relevance by noisy-OR weighted in logit space."""
    per_claim = sigmoid((1 + beta) * logit(p_claim_k) - beta * logit(p_claim_0))
    s_ev = aggregate(per_claim, how)
    s_rel = float(sigmoid(w_rel * logit(p_irrelevant)))
    return float(1 - (1 - s_ev) * (1 - s_rel)), s_ev, s_rel


def run(backend, items, normalise=True, decompose=True, max_tokens=200):
    answers = [it["answer"] for it in items]
    if normalise:
        outs = backend.chat([P.normalise_messages(a, it["question"]) for a, it in zip(answers, items)],
                            max_tokens=max_tokens, temperature=0.0, top_p=1.0)
        answers = [clean(o) or a for o, a in zip(outs, answers)]
    if decompose:
        outs = backend.chat([P.decompose_messages(a) for a in answers], max_tokens=max_tokens, temperature=0.0, top_p=1.0)
        claims = [parse_claims(o, a) for o, a in zip(outs, answers)]
    else:
        claims = [[a] for a in answers]
    flat, owner = [], []
    for i, cs in enumerate(claims):
        for c in cs:
            flat.append(c); owner.append(i)
    owner = np.array(owner)
    # label probs over (A, B): column 1 is 'not supported'
    pk = backend.label_probs([P.verify_messages(c, items[i]["knowledge"]) for c, i in zip(flat, owner)], labels=("A", "B"))[:, 1]
    p0 = backend.label_probs([P.prior_messages(c) for c in flat], labels=("A", "B"))[:, 1]
    prel = backend.label_probs([P.relevance_messages(it["question"], a) for it, a in zip(items, answers)], labels=("A", "B"))[:, 1]
    recs = []
    for i, it in enumerate(items):
        m = owner == i
        recs.append(dict(id=it["id"], label=it["label"], difficulty=it["difficulty"], category=it["category"],
                         normalised=answers[i], claims=claims[i], p_claim_k=pk[m].tolist(), p_claim_0=p0[m].tolist(),
                         p_irrelevant=float(prel[i])))
    return recs


def score_records(recs, beta=0.5, how="max"):
    for r in recs:
        s, s_ev, s_rel = rice_score(r["p_claim_k"], r["p_claim_0"], r["p_irrelevant"], beta=beta, how=how)
        r.update(p_halluc=s, s_evidence=s_ev, s_relevance=s_rel, pred_robust=int(s >= 0.5), pred_official=int(s >= 0.5))
    return recs


def fused_features(recs):
    """Per-judgement features for a cross-fitted fusion (as EviCon-L): claim stats + relevance."""
    X = []
    for r in recs:
        lk, l0 = logit(r["p_claim_k"]), logit(r["p_claim_0"])
        X.append([lk.max(), lk.mean(), l0.max(), (lk - l0).max(), (lk - l0).mean(), len(lk), logit(r["p_irrelevant"])])
    return np.array(X)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="vllm")
    ap.add_argument("--model", required=True)
    ap.add_argument("--split", default="all")
    ap.add_argument("--data-path", default=None)
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--no-normalise", action="store_true")
    ap.add_argument("--no-decompose", action="store_true")
    ap.add_argument("--beta", type=float, default=0.5)
    ap.add_argument("--agg", default="max", choices=["max", "mean", "noisy_or"])
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--chunk", type=int, default=2000)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    kw = dict(tensor_parallel_size=args.tp) if args.backend == "vllm" else {}
    backend = make_backend(args.backend, args.model, **kw)
    samples = load_medhallu(args.split, path=args.data_path, max_samples=args.max_samples)
    items = make_judgements(samples, protocol="both", seed=0)
    abl = ("" if not args.no_normalise else "-nonorm") + ("" if not args.no_decompose else "-nodecomp")
    tag = f"{args.model.split('/')[-1]}__rice{abl}__K__both__s0"
    partial = out / f"{tag}.partial.jsonl"
    raw = [json.loads(l) for l in open(partial)] if partial.exists() else []
    for c in range(len(raw), len(items), args.chunk):  # resumable in chunks
        part = run(backend, items[c:c + args.chunk], not args.no_normalise, not args.no_decompose)
        with open(partial, "a") as f:
            for r in part:
                f.write(json.dumps(r) + "\n")
        raw += part
        print(f"{tag}: {len(raw)}/{len(items)}", flush=True)
    recs = score_records(raw, args.beta, args.agg)
    with open(out / f"{tag}.jsonl", "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    y = [r["label"] for r in recs]
    m = score_metrics(y, [r["p_halluc"] for r in recs], [r["difficulty"] for r in recs])
    json.dump(m, open(out / f"{tag}.metrics.json", "w"), indent=1, default=float)
    print(tag, {k: m.get(k) for k in ("auroc", "f1", "hard_auroc")})
    return recs, m


if __name__ == "__main__":
    main()
