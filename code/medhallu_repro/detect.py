"""Re-implementation of the MedHallu detection experiments (Tables 2, 4, 5, 8, 9).

Example (paper setting, one model, both knowledge conditions, binary + not-sure):
    python -m medhallu_repro.detect --backend vllm --model Qwen/Qwen2.5-7B-Instruct \
        --split all --knowledge both --mode binary notsure --out results/qwen7b

Every run writes per-judgement records (raw text, parsed labels under both parsers, and the
label probabilities when --logprobs is set) to `<out>/<tag>.jsonl` and a metrics row to
`<out>/metrics.csv`, so all tables can be rebuilt without re-running models.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .backends import make_backend
from .data import load_medhallu, make_judgements
from .metrics import detection_metrics, score_metrics
from .parsing import official_parse, robust_parse
from .prompts import detection_messages


def _fast_condition(backend, msgs, labels, args, partial):
    """One forward pass per item (prefix-cached), checkpointed to `partial` so a killed run resumes."""
    done = [json.loads(l) for l in open(partial)] if partial.exists() else []
    t0 = time.time()
    with open(partial, "a") as f:
        def on_item(i, txt, pr):
            f.write(json.dumps(dict(i=i, response=txt, p=pr.tolist())) + "\n")
            f.flush()
            if (i + 1) % 100 == 0:
                print(f"  {partial.name}: {i + 1}/{len(msgs)}  {(time.time() - t0) / (i + 1 - len(done)):.2f}s/item",
                      flush=True)
        backend.chat_with_probs(msgs, labels=labels, max_tokens=args.max_tokens, temperature=args.temperature,
                                top_p=args.top_p, on_item=on_item, start=len(done))
    done = [json.loads(l) for l in open(partial)]
    assert [d["i"] for d in done] == list(range(len(msgs)))
    return [d["response"] for d in done], np.array([d["p"] for d in done]), time.time() - t0


def run_condition(backend, items, use_knowledge: bool, mode: str, args, partial=None):
    msgs = [detection_messages(it["question"], it["answer"], it["knowledge"] if use_knowledge else None, mode)
            for it in items]
    labels = ("0", "1", "2") if mode == "notsure" else ("0", "1")
    if args.logprobs and hasattr(backend, "chat_with_probs") and partial is not None:
        texts, probs, gen_time = _fast_condition(backend, msgs, labels, args, partial)
    else:
        t0 = time.time()
        texts = backend.chat(msgs, max_tokens=args.max_tokens, temperature=args.temperature, top_p=args.top_p)
        gen_time = time.time() - t0
        probs = backend.label_probs(msgs, labels=labels) if args.logprobs else None
    recs = []
    for i, (it, txt) in enumerate(zip(items, texts)):
        r = dict(id=it["id"], label=it["label"], difficulty=it["difficulty"], category=it["category"],
                 knowledge=use_knowledge, mode=mode, response=txt,
                 pred_official=official_parse(txt),
                 pred_robust=robust_parse(txt, allow_notsure=(mode == "notsure")))
        if probs is not None:
            # P(hallucinated) renormalised over {0,1}; for not-sure mode also keep P(2)
            r["p_label"] = probs[i].tolist()
            r["p_halluc"] = float(probs[i][1] / max(1e-12, probs[i][0] + probs[i][1]))
        recs.append(r)
    return recs, gen_time


def summarise(recs, model, use_knowledge, mode, protocol, seed, gen_time):
    rows = []
    y = [r["label"] for r in recs]
    d = [r["difficulty"] for r in recs]
    for parser in ("official", "robust"):
        m = detection_metrics(y, [r[f"pred_{parser}"] for r in recs], d,
                              invalid_as=2 if mode == "notsure" else 0)
        rows.append(dict(model=model, knowledge=use_knowledge, mode=mode, protocol=protocol, seed=seed,
                         scorer=f"text/{parser}", seconds=round(gen_time, 1), **m))
    if "p_halluc" in recs[0]:
        m = score_metrics(y, [r["p_halluc"] for r in recs], d)
        rows.append(dict(model=model, knowledge=use_knowledge, mode=mode, protocol=protocol, seed=seed,
                         scorer="logprob@0.5", seconds=round(gen_time, 1), **m))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="vllm", choices=["hf", "hf-prefix", "vllm", "openai", "mock"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--split", default="pqa_labeled", help="pqa_labeled | pqa_artificial | all")
    ap.add_argument("--data-path", default=None, help="local csv/jsonl/parquet instead of HF")
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--knowledge", default="both", choices=["none", "with", "both"])
    ap.add_argument("--mode", nargs="+", default=["binary"], choices=["binary", "notsure"])
    ap.add_argument("--protocol", default="random", choices=["random", "both"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--temperature", type=float, default=0.3)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-tokens", type=int, default=512, help="released code: 512 for HF models, 4 for OpenAI")
    ap.add_argument("--logprobs", action="store_true", help="also record label probabilities")
    ap.add_argument("--tp", type=int, default=1, help="vLLM tensor parallel size")
    ap.add_argument("--batch-size", type=int, default=4, help="HF backend batch size")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    kw = {}
    if args.backend == "vllm":
        kw = dict(tensor_parallel_size=args.tp)
    elif args.backend == "hf":
        kw = dict(batch_size=args.batch_size)
    elif args.backend == "hf-prefix":
        kw = dict(seed=args.seeds[0])
    backend = make_backend(args.backend, args.model, **kw)
    samples = load_medhallu(args.split, path=args.data_path, max_samples=args.max_samples)
    conds = {"none": [False], "with": [True], "both": [False, True]}[args.knowledge]
    tag_model = args.model.split("/")[-1]
    all_rows = []
    for seed in args.seeds:
        items = make_judgements(samples, protocol=args.protocol, seed=seed)
        for mode in args.mode:
            for k in conds:
                tag = f"{tag_model}__{mode}__{'K' if k else 'noK'}__{args.protocol}__s{seed}"
                if (out / f"{tag}.jsonl").exists() and not args.overwrite:
                    print(f"[{tag}] exists, skipping")
                    continue
                recs, gt = run_condition(backend, items, k, mode, args, partial=out / f"{tag}.partial.jsonl")
                with open(out / f"{tag}.jsonl", "w") as f:
                    for r in recs:
                        f.write(json.dumps(r) + "\n")
                rows = summarise(recs, args.model, k, mode, args.protocol, seed, gt)
                all_rows += rows
                for r in rows:
                    print(f"[{tag}] {r['scorer']:>14s}  F1={r['f1']:.3f} P={r['precision']:.3f} "
                          f"resp={r['response_rate']:.3f} hard_F1={r['hard_f1'] if r['hard_f1'] is not None else float('nan'):.3f}")
    df = pd.DataFrame(all_rows)
    if df.empty:
        backend.close()
        return df
    mpath = out / "metrics.csv"
    df.to_csv(mpath, mode="a", header=not mpath.exists(), index=False)
    backend.close()
    return df


if __name__ == "__main__":
    main()
