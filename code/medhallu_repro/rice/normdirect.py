"""RICE+ component: the paper's direct detection prompt applied to the NORMALISED answer.

RICE stores the register-normalised answer of every judgement (`normalised` in its jsonl). Here
the judge gives its usual single-token verdict (P('1') vs P('0')) on that normalised answer with
the evidence, so the verdict cannot use hedges or boosters. Output has the `detect` record format.

    python -m medhallu_repro.rice.normdirect --backend vllm --model Qwen/Qwen2.5-14B-Instruct \
        --data-path data/x.csv --rice results/rice/x/Qwen2.5-14B-Instruct__rice__K__both__s0.jsonl --out results/rice/x
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..backends import make_backend
from ..data import load_medhallu, make_judgements
from ..metrics import score_metrics
from ..prompts import detection_messages


def build_messages(items, rice_recs):
    assert len(items) == len(rice_recs), "RICE run and dataset do not match"
    msgs = []
    for it, r in zip(items, rice_recs):
        assert it["id"] == r["id"] and it["label"] == r["label"], (it["id"], r["id"])
        msgs.append(detection_messages(it["question"], r.get("normalised") or it["answer"], it["knowledge"], "binary"))
    return msgs


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="vllm")
    ap.add_argument("--model", required=True)
    ap.add_argument("--data-path", required=True)
    ap.add_argument("--rice", required=True, help="RICE jsonl of the same model on the same dataset")
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--chunk", type=int, default=4000)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = f"{args.model.split('/')[-1]}__ricenorm__K__both__s0"
    final = out / f"{tag}.jsonl"
    if final.exists():
        print("exists:", final)
        return
    items = make_judgements(load_medhallu(path=args.data_path), protocol="both", seed=0)
    rice = [json.loads(l) for l in open(args.rice) if l.strip()]
    msgs = build_messages(items, rice)
    kw = dict(tensor_parallel_size=args.tp) if args.backend == "vllm" else {}
    backend = make_backend(args.backend, args.model, **kw)
    partial = out / f"{tag}.partial.jsonl"
    done = [json.loads(l) for l in open(partial)] if partial.exists() else []
    for c in range(len(done), len(msgs), args.chunk):
        P = backend.label_probs(msgs[c:c + args.chunk], labels=("0", "1"))
        with open(partial, "a") as f:
            for it, p in zip(items[c:c + args.chunk], P):
                ph = float(p[1] / max(1e-12, p[0] + p[1]))
                rec = dict(id=it["id"], label=it["label"], difficulty=it["difficulty"], category=it["category"],
                           p_halluc=ph, pred_robust=int(ph >= 0.5), pred_official=int(ph >= 0.5))
                f.write(json.dumps(rec) + "\n")
                done.append(rec)
        print(f"{tag}: {len(done)}/{len(msgs)}", flush=True)
    with open(final, "w") as f:
        for r in done:
            f.write(json.dumps(r) + "\n")
    m = score_metrics([r["label"] for r in done], [r["p_halluc"] for r in done], [r["difficulty"] for r in done])
    print(tag, "AUROC", m.get("auroc"))


if __name__ == "__main__":
    main()
