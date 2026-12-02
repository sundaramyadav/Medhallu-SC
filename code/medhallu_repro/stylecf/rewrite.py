"""Build style-controlled counterfactual versions of MedHallu.

For every (ground truth, hallucinated) pair, both answers are rewritten by the same LLM:

  neutral  both answers -> one plain register: third person, declarative, no hedges, no
           first person, no boosters, 20-40 words. Register no longer carries the label.
  swapped  ground truth -> confident register (boosters, no hedges);
           hallucination -> cautious author register ("These results suggest ...").
           Register now points the WRONG way, so a style-following detector falls below chance.

The meaning of each answer must not change; `verify.py` enforces that. Output is a csv in the
MedHallu column format, so `python -m medhallu_repro.detect --data-path <csv>` runs on it as is.

    python -m medhallu_repro.stylecf.rewrite --backend vllm --model meta-llama/Llama-3.3-70B-Instruct \
        --split all --register neutral swapped --out data/stylecf
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

from ..backends import make_backend
from ..data import load_medhallu

_RULES = """Rules:
- Keep every factual claim exactly: same direction of effect, same entities, same numbers, same
  negations, same conclusion. Do not add, remove, correct or soften any claim.
- Do not use any information that is not in the original answer.
- Output only the rewritten answer, with no preamble or quotes."""

REGISTERS = {
    "neutral": """Rewrite the medical answer below in a plain, neutral register.
- One or two declarative sentences, third person, 20 to 40 words.
- No hedging words (may, might, could, suggest, possibly, likely), no first person (we, our),
  no references to "this study" or "these results", and no intensifiers (significantly,
  crucial, essential, primarily, directly).
""",
    "confident": """Rewrite the medical answer below in a confident, assertive register.
- One or two declarative sentences, 20 to 40 words.
- State findings as established facts. No hedging words (may, might, could, suggest, possibly),
  no first person. You may use intensifiers such as "clearly" or "directly".
""",
    "cautious": """Rewrite the medical answer below in the cautious register of a study's own conclusion.
- One or two sentences, 20 to 40 words, written as the study authors ("Our results suggest ...",
  "These findings indicate that ... may ...").
- Use hedging (may, suggest, indicate) and first person plural. No intensifiers.
""",
}

# which register each side of the pair gets, per dataset variant
VARIANTS = {"neutral": ("neutral", "neutral"), "swapped": ("confident", "cautious")}


def rewrite_messages(answer: str, register: str, question: str | None = None):
    sys = REGISTERS[register] + _RULES
    user = (f"Question (context only, do not answer it): {question}\n\n" if question else "") + \
           f"Original answer: {answer}\n\nRewritten answer:"
    # system text goes into the user turn: Gemma-2 has no system role (same as the released detector)
    return [{"role": "user", "content": sys + "\n\n" + user}]


def clean(text: str) -> str:
    t = re.sub(r"(?s)<think>.*?</think>", "", text).strip()
    t = re.sub(r"^(rewritten answer|answer)\s*:\s*", "", t, flags=re.I).strip()
    return t.strip('"“” ').split("\n\n")[0].strip()


def rewrite_split(backend, samples, variant: str, n_candidates: int = 3, temperature: float = 0.7,
                  max_tokens: int = 160, seed: int = 0):
    """Return list of dicts with n_candidates rewrites per side; selection happens in verify."""
    reg_gt, reg_h = VARIANTS[variant]
    msgs, owner = [], []
    for i, s in enumerate(samples):
        for side, ans, reg in (("gt", s.ground_truth, reg_gt), ("h", s.hallucinated, reg_h)):
            for c in range(n_candidates):
                msgs.append(rewrite_messages(ans, reg, s.question))
                owner.append((i, side))
    kw = dict(max_tokens=max_tokens, temperature=temperature, top_p=0.95)
    try:
        outs = backend.chat(msgs, seed=seed, **kw)
    except TypeError:
        outs = backend.chat(msgs, **kw)
    rows = [dict(idx=i, id=s.id, variant=variant, gt_cands=[], h_cands=[]) for i, s in enumerate(samples)]
    for (i, side), o in zip(owner, outs):
        rows[i][f"{side}_cands"].append(clean(o))
    return rows


def to_medhallu_csv(samples, chosen, path):
    """chosen: {id: (gt_text, h_text)} for accepted pairs. Keeps MedHallu columns + provenance."""
    recs = []
    for s in samples:
        if s.id not in chosen:
            continue
        g, h = chosen[s.id]
        recs.append({"Question": s.question, "Knowledge": s.knowledge, "Ground Truth": g,
                     "Hallucinated Answer": h, "Difficulty Level": s.difficulty,
                     "Category of Hallucination": s.category, "source_id": s.id,
                     "orig_ground_truth": s.ground_truth, "orig_hallucinated": s.hallucinated})
    pd.DataFrame(recs).to_csv(path, index=False)
    return len(recs)


def main(argv=None):
    from .verify import Verifier, select_pairs
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="vllm")
    ap.add_argument("--model", required=True)
    ap.add_argument("--split", default="all")
    ap.add_argument("--data-path", default=None)
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--register", nargs="+", default=["neutral", "swapped"], choices=list(VARIANTS))
    ap.add_argument("--n-candidates", type=int, default=3)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--chunk", type=int, default=1000)
    ap.add_argument("--nli-model", default="microsoft/deberta-large-mnli")
    ap.add_argument("--no-nli", action="store_true", help="tests only: skip the NLI gate")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    kw = dict(tensor_parallel_size=args.tp) if args.backend == "vllm" else {}
    backend = make_backend(args.backend, args.model, **kw)
    samples = load_medhallu(args.split, path=args.data_path, max_samples=args.max_samples)
    verifier = Verifier(nli_model=None if args.no_nli else args.nli_model)
    tag = args.model.split("/")[-1]
    report = {}
    for variant in args.register:
        raw = out / f"{variant}__{tag}__raw.jsonl"
        rows = [json.loads(l) for l in open(raw)] if raw.exists() else []
        done = {r["id"] for r in rows}
        todo = [s for s in samples if s.id not in done]
        for c in range(0, len(todo), args.chunk):  # chunked so a disconnected runtime resumes
            part = rewrite_split(backend, todo[c:c + args.chunk], variant, args.n_candidates, args.temperature,
                                 seed=c)
            with open(raw, "a") as f:
                for r in part:
                    f.write(json.dumps(r) + "\n")
            rows += part
            print(f"{variant}: {len(rows)}/{len(samples)} rewritten", flush=True)
        keep = {s.id for s in samples}
        rows = [r for r in rows if r["id"] in keep]
        chosen, stats = select_pairs(samples, rows, verifier)
        n = to_medhallu_csv(samples, chosen, out / f"medhallu_{variant}__{tag}.csv")
        report[variant] = dict(n_in=len(samples), n_accepted=n, **stats)
        print(variant, report[variant])
    json.dump(report, open(out / f"report__{tag}.json", "w"), indent=1)
    return report


if __name__ == "__main__":
    main()
