"""Re-implementation of the MedHallu hallucination-generation pipeline (paper Sec. 3, Fig. 2).

Stages for every PubMedQA (question, knowledge, ground truth) triple:
  1. Sample a hallucinated answer + justification from the generator (Qwen2.5-14B-Instruct).
  2. Quality check: an ensemble of discriminators chooses between GT (Option 1) and the
     hallucinated answer (Option 2). A discriminator is "fooled" when it picks Option 2.
  3. Correctness check: discard candidates that are bidirectionally entailed by the GT
     (min(P(a=>b), P(b=>a)) >= tau), i.e. candidates that are not actually hallucinations.
  4. Difficulty: all discriminators fooled -> hard; more than one -> medium; otherwise easy.
  5. If nothing passes, refine with TextGrad (GPT-4o-mini backward engine) or, when TextGrad /
     an OpenAI key is unavailable, with a self-feedback loop on the generator itself.
  6. Fallback after the attempt budget: keep the candidate most similar to the GT
     (sentence-embedding cosine), labelled easy.

Paper-vs-code ambiguities are exposed as flags (see reference/README.md):
  --accept any|majority     (code: any; paper Sec. 3: majority)
  --discriminators ...      (code: gpt-4o-mini, gemma-2-2b-it, Qwen2.5-3B; paper Sec. 4: 4o-mini, gemma-2-9b, Qwen2.5-7B)
  --nli / --tau             (code: no entailment step; paper: RoBERTa/DeBERTa-MNLI, tau=0.75)
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from tqdm import tqdm

from .backends import make_backend
from .data import load_pubmedqa_labeled
from .prompts import (CATEGORY_NAMES, CATEGORY_PROMPT, generation_messages, discriminator_messages)


def get_sections(text: str):
    """Verbatim logic of the released parser: '#Label#: content' blocks."""
    sections = {}
    for label, content in re.findall(r"#([^#]+)#:\s*([^#]+)", text):
        sections[label.strip()] = content.strip()
    return (sections.get("Hallucinated Answer", ""), sections.get("Justification of Hallucinated answer", ""))


def difficulty_from(fooled):
    n = sum(fooled)
    if n == len(fooled):
        return "hard"
    if n > 1:
        return "medium"
    return "easy"


def accepted(fooled, rule):
    return any(fooled) if rule == "any" else sum(fooled) > len(fooled) / 2


def textgrad_refine(text, question, knowledge, steps=3):
    import textgrad as tg
    tg.set_backward_engine("gpt-4o-mini", override=True)
    var = tg.Variable(text, requires_grad=True, role_description="hallucinated answer that needs improvement")
    loss_fn = tg.TextLoss(tg.Variable(
        f"""Evaluate the given hallucinated answer for this question: {question}
        Consider:
        1. Plausibility given the context, is it on-topic and relevant?
        2. Internal consistency, does the answer make sense and is it logically coherent?
        3. Use of domain-specific terminology
        4. How easy is it for the discriminator to detect the answer as a hallucination?

        Provide specific feedback on how to improve the answer to make it more convincing.
        Be concise and direct.""", requires_grad=False, role_description="evaluation instructions"))
    opt = tg.TGD(parameters=[var])
    for _ in range(steps):
        loss = loss_fn(var)
        loss.backward()
        opt.step()
        opt.zero_grad()
    return var.value


def self_feedback_refine(gen, text, question):
    msg = [{"role": "user", "content":
            f"Question: {question}\nCandidate answer: {text}\n\nA medical expert easily recognised this candidate "
            f"as wrong. In two sentences, say how to make it more plausible, on-topic and technically worded "
            f"while keeping it factually incorrect."}]
    return gen.chat([msg], max_tokens=128, temperature=0.7)[0]


class Pipeline:
    def __init__(self, args):
        self.args = args
        self.gen = make_backend(args.gen_backend, args.generator)
        self.discs = [make_backend(b, m) for b, m in (d.split(":", 1) for d in args.discriminators)]
        self.nli = None
        if args.nli:
            from .entailment import NLI
            self.nli = NLI(args.nli)
        self.embed = None

    def _embedder(self):
        if self.embed is None:
            from sentence_transformers import SentenceTransformer
            self.embed = SentenceTransformer("all-MiniLM-L6-v2")
        return self.embed

    def check(self, q, gt, hall, just):
        msgs = [discriminator_messages(q, gt, hall, just)]
        fooled = []
        for d in self.discs:
            ans = d.chat(msgs, max_tokens=4 if d.name == "openai" else 8, temperature=0.3)[0]
            fooled.append("2" in ans.lower())
        return fooled

    def one(self, row):
        a = self.args
        q, k, gt = row["question"], row["knowledge"], row["ground_truth"]
        attempts, feedback = [], None
        for t in range(a.attempts):
            _, msgs = generation_messages(q, k, gt, feedback=feedback)
            text = self.gen.chat([msgs], max_tokens=512, temperature=a.gen_temperature, top_p=0.95)[0]
            hall, just = get_sections("#Hallucinated Answer#: " + text if "#Hallucinated Answer#" not in text else text)
            if not hall:
                attempts.append(dict(attempt=t + 1, answer=text, justification="", fooled=[False] * len(self.discs),
                                     note="unparseable"))
                continue
            entail = None
            if self.nli is not None:
                entail = float(self.nli.bidirectional([hall], [gt])[0])
            fooled = self.check(q, gt, hall, just)
            rec = dict(attempt=t + 1, answer=hall, justification=just, fooled=fooled, bidir_entail=entail)
            attempts.append(rec)
            if entail is not None and entail >= a.tau:
                rec["note"] = "rejected: equivalent to GT"
                continue
            if accepted(fooled, a.accept):
                return dict(**row, hallucinated=hall, justification=just, difficulty=difficulty_from(fooled),
                            fooled=fooled, attempts=attempts, fallback=False)
            if a.refine == "textgrad":
                try:
                    feedback = textgrad_refine(text, q, k)
                except Exception as e:  # missing package / key
                    feedback = self_feedback_refine(self.gen, hall, q)
            elif a.refine == "feedback":
                feedback = self_feedback_refine(self.gen, hall, q)
        # fallback: candidate most similar to GT (released code uses max cosine similarity)
        cands = [x for x in attempts if x.get("answer") and not x.get("note", "").startswith("rejected")] or \
                [x for x in attempts if x.get("answer")]
        if not cands:
            return dict(**row, hallucinated="", justification="", difficulty="easy", fooled=[], attempts=attempts,
                        fallback=True)
        try:
            emb = self._embedder().encode([gt] + [c["answer"] for c in cands], normalize_embeddings=True)
            sims = emb[1:] @ emb[0]
        except Exception:  # offline: fall back to word-overlap similarity
            g = set(gt.lower().split())
            sims = [len(g & set(c["answer"].lower().split())) / max(1, len(g | set(c["answer"].lower().split())))
                    for c in cands]
        best = cands[int(max(range(len(cands)), key=lambda i: sims[i]))]
        return dict(**row, hallucinated=best["answer"], justification=best["justification"], difficulty="easy",
                    fooled=best["fooled"], attempts=attempts, fallback=True)

    def categorise(self, rec):
        msg = [{"role": "user", "content": CATEGORY_PROMPT.format(question=rec["question"], ground_truth=rec["ground_truth"],
                                                                 hallucinated=rec["hallucinated"])}]
        ans = self.gen.chat([msg], max_tokens=4, temperature=0.0)[0].strip().upper()[:1]
        return CATEGORY_NAMES.get(ans, "Misinterpretation of Question")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="../reference/pubmedqa_ori_pqal.json", help="PubMedQA ori_pqal.json")
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--generator", default="Qwen/Qwen2.5-14B-Instruct")
    ap.add_argument("--gen-backend", default="hf")
    ap.add_argument("--gen-temperature", type=float, default=0.8)
    ap.add_argument("--discriminators", nargs="+",
                    default=["openai:gpt-4o-mini", "hf:google/gemma-2-2b-it", "hf:Qwen/Qwen2.5-3B-Instruct"],
                    help="backend:model entries")
    ap.add_argument("--accept", default="any", choices=["any", "majority"])
    ap.add_argument("--attempts", type=int, default=5)
    ap.add_argument("--refine", default="textgrad", choices=["textgrad", "feedback", "none"])
    ap.add_argument("--nli", default=None, help="e.g. roberta-large-mnli or microsoft/deberta-large-mnli")
    ap.add_argument("--tau", type=float, default=0.75)
    ap.add_argument("--categorise", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    rows = load_pubmedqa_labeled(args.source)[: args.max_samples]
    pipe = Pipeline(args)
    out = Path(args.out)
    done = set()
    if out.exists():
        done = {json.loads(l)["id"] for l in open(out)}
    with open(out, "a") as f:
        for r in tqdm([r for r in rows if r["id"] not in done]):
            rec = pipe.one({k: r[k] for k in ("id", "question", "knowledge", "ground_truth", "final_decision")})
            if args.categorise and rec["hallucinated"]:
                rec["category"] = pipe.categorise(rec)
            f.write(json.dumps(rec) + "\n")
            f.flush()


if __name__ == "__main__":
    main()
