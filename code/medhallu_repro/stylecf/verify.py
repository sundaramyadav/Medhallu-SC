"""Acceptance gates for counterfactual rewrites.

Gate v2 (default; v1 was too strict, see below). The rewrites change register on purpose: they
add or remove hedges ("may", "our results suggest"). Plain NLI treats "X may reduce Y" and "X
reduces Y" as non-equivalent, so v1 (bidirectional entailment >= 0.6 on the raw text) rejected
exactly the rewrites the benchmark needs (19.7% neutral / 5.8% swapped acceptance on 10k). v2:
  * strips register markers (hedges, boosters, author framing) from BOTH texts before NLI, so
    only factual content is compared;
  * is asymmetric by label. Ground truth (label 0) may be condensed: original => rewrite must be
    entailed and no number may be invented. Hallucination (label 1) must keep everything that makes
    it wrong: entailment both ways and the same numbers;
  * rejects any candidate that contradicts its original in either direction.

A rewrite is accepted only if it keeps the meaning of the original answer:
  1. bidirectional entailment with the original >= tau (NLI cross-encoder), both directions,
  2. the same set of numbers, and the same negation polarity,
  3. it does not entail / is not entailed by the OTHER answer of the pair (labels stay distinct),
  4. length within [min_words, max_words].
Among accepted candidates per side we pick the one with highest meaning preservation; for the
pair we then prefer the combination with the smallest length gap, so length carries no label.
"""
from __future__ import annotations

import itertools
import re

import numpy as np

_NUM = re.compile(r"\d+(?:\.\d+)?")
_NEG = re.compile(r"\b(no|not|none|neither|nor|without|never|fail(?:s|ed)?\s+to|lack(?:s|ed)?|absence)\b", re.I)


_FRAMES = [
    r"\b(?:our|these|the present|this study'?s?|the|such) (?:results|findings|data|observations?)(?: of this study)?"
    r" (?:suggest|suggests|indicate|indicates|show|shows|demonstrate|demonstrates|support|supports|imply|implies)(?: that)?",
    r"\b(?:we|this study|the present study|this analysis) (?:found|find|conclude|concluded|observed|observe|suggest|show|showed|demonstrate|demonstrated)(?: that)?",
    r"\bit (?:appears|seems|is likely|is possible) that", r"\bthere is (?:some )?evidence that",
    r"\bin (?:this|our) (?:study|cohort|population)\b",
]
_MARKERS = (r"\b(?:may|might|could|possibly|potentially|probably|likely|perhaps|clearly|directly|significantly|"
            r"strongly|crucially|markedly|substantially|essentially|primarily|predominantly|indeed|certainly)\b")


def destyle(t: str) -> str:
    """Remove register markers so NLI compares factual content only. 'may reduce' -> 'reduce'."""
    x = t
    for f in _FRAMES:
        x = re.sub(f, "", x, flags=re.I)
    x = re.sub(_MARKERS, "", x, flags=re.I)
    x = re.sub(r"\b(?:be|been)\s+(?=\w+ed\b)", "is ", x)  # 'may be associated' -> 'is associated'
    x = re.sub(r"\s+([,.;])", r"\1", re.sub(r"\s{2,}", " ", x)).strip(" ,;")
    return x[:1].upper() + x[1:] if x else t


def numbers(t):
    return sorted(set(_NUM.findall(t)))


def negated(t):
    return len(_NEG.findall(t)) % 2 == 1


class Verifier:
    def __init__(self, nli_model: str | None = "microsoft/deberta-large-mnli", tau: float = 0.5,
                 tau_other: float = 0.8, min_words: int = 8, max_words: int = 60, nli=None,
                 version: int = 2, max_contra: float = 0.2):
        self.tau, self.tau_other, self.min_w, self.max_w = tau, tau_other, min_words, max_words
        self.version, self.max_contra = version, max_contra
        self.nli = nli
        if self.nli is None and nli_model:
            from ..entailment import NLI
            self.nli = NLI(nli_model)

    def preserve(self, originals, rewrites, sides=None):
        """Meaning-preservation score in [0, 1] per (original, rewrite); 1.0 without an NLI model.
        v1: min(P(o => r), P(r => o)) on raw text.
        v2: on destyled text; ground truth needs o => r, hallucination needs both directions; a
            contradiction above max_contra in either direction gives 0."""
        if self.nli is None:
            return np.ones(len(rewrites))
        if self.version == 1:
            return self.nli.bidirectional(list(originals), list(rewrites))
        o = [destyle(x) for x in originals]
        r = [destyle(x) for x in rewrites]
        fwd, bwd = self.nli.probs(o, r), self.nli.probs(r, o)  # columns: contradiction, neutral, entailment
        sides = sides or ["h"] * len(r)
        ent = np.array([f[2] if sd == "gt" else min(f[2], b[2]) for f, b, sd in zip(fwd, bwd, sides)])
        contra = np.maximum(fwd[:, 0], bwd[:, 0])
        return np.where(contra > self.max_contra, 0.0, ent)

    def static_ok(self, orig, rew, side="h"):
        n = len(rew.split())
        if not (self.min_w <= n <= self.max_w) or negated(destyle(orig)) != negated(destyle(rew)):
            return False
        if self.version == 2 and side == "gt":  # a condensed ground truth may drop numbers, never add one
            return set(numbers(rew)) <= set(numbers(orig))
        return numbers(orig) == numbers(rew)


def select_pairs(samples, rows, verifier: Verifier):
    by_id = {s.id: s for s in samples}
    # score all candidates in one batch
    orig, rew, key, sides = [], [], [], []
    for r in rows:
        s = by_id[r["id"]]
        for side, src in (("gt", s.ground_truth), ("h", s.hallucinated)):
            for j, c in enumerate(r[f"{side}_cands"]):
                if verifier.static_ok(src, c, side):  # NLI only on candidates that pass the cheap gates
                    orig.append(src); rew.append(c); key.append((r["id"], side, j)); sides.append(side)
    pres = verifier.preserve(orig, rew, sides) if rew else np.zeros(0)
    score = {k: float(p) for k, p in zip(key, pres)}
    stats = dict(rejected_static=0, rejected_nli=0, rejected_collapse=0, rejected_no_candidate=0)
    chosen, cross_q = {}, []
    for r in rows:
        s = by_id[r["id"]]
        ok = {}
        for side, src in (("gt", s.ground_truth), ("h", s.hallucinated)):
            ok[side] = []
            for j, c in enumerate(r[f"{side}_cands"]):
                if not verifier.static_ok(src, c, side):
                    stats["rejected_static"] += 1
                elif score[(r["id"], side, j)] < verifier.tau:
                    stats["rejected_nli"] += 1
                else:
                    ok[side].append((score[(r["id"], side, j)], c))
        if not ok["gt"] or not ok["h"]:
            stats["rejected_no_candidate"] += 1
            continue
        best = min(itertools.product(ok["gt"], ok["h"]),
                   key=lambda p: (abs(len(p[0][1].split()) - len(p[1][1].split())), -(p[0][0] + p[1][0])))
        chosen[s.id] = (best[0][1], best[1][1])
        cross_q.append((s.id, best[0][1], best[1][1]))
    # gate 3: the two rewritten answers must not mean the same thing
    if verifier.nli is not None and cross_q:
        same = verifier.nli.bidirectional([g for _, g, _ in cross_q], [h for _, _, h in cross_q])
        for (sid, _, _), v in zip(cross_q, same):
            if v >= verifier.tau_other:
                chosen.pop(sid, None)
                stats["rejected_collapse"] += 1
    stats["gate_version"] = verifier.version
    if chosen:
        gaps = [len(g.split()) - len(h.split()) for g, h in chosen.values()]
        stats["mean_len_gap_gt_minus_h"] = float(np.mean(gaps))
    return chosen, stats


def main(argv=None):
    """Re-select pairs from cached rewrite candidates (no LLM needed), e.g. after changing the gate.

    python -m medhallu_repro.stylecf.verify --data-path data/medhallu_all_10k.csv \
        --raw stylecf_data/neutral__X__raw.jsonl --out stylecf_data/medhallu_neutral__X.csv
    """
    import argparse
    import json
    from ..data import load_medhallu
    from .rewrite import to_medhallu_csv
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-path", required=True)
    ap.add_argument("--raw", required=True, nargs="+")
    ap.add_argument("--out", required=True, nargs="+", help="one csv per --raw")
    ap.add_argument("--report", default=None)
    ap.add_argument("--nli-model", default="microsoft/deberta-large-mnli")
    ap.add_argument("--gate", type=int, default=2)
    ap.add_argument("--tau", type=float, default=0.5)
    args = ap.parse_args(argv)
    samples = load_medhallu(path=args.data_path)
    v = Verifier(nli_model=args.nli_model, version=args.gate, tau=args.tau)
    report = {}
    for raw, out in zip(args.raw, args.out):
        rows = [json.loads(l) for l in open(raw) if l.strip()]
        keep = {r["id"] for r in rows}
        sub = [s for s in samples if s.id in keep]
        chosen, stats = select_pairs(sub, rows, v)
        n = to_medhallu_csv(sub, chosen, out)
        report[out] = dict(n_in=len(sub), n_accepted=n, **stats)
        print(out, report[out], flush=True)
    if args.report:
        json.dump(report, open(args.report, "w"), indent=1)
    return report


if __name__ == "__main__":
    main()
