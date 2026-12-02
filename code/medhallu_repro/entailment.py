"""Bidirectional entailment (correctness check in the generation pipeline, Sec. 3) and the
semantic analysis of fooled vs. non-fooled hallucinations (Sec. 5.3, Table 3)."""
from __future__ import annotations

import argparse

import numpy as np


class NLI:
    """Wrapper around an MNLI cross-encoder. The paper names both roberta-large-mnli (Sec. 3,
    released code) and microsoft/deberta-large-mnli (Sec. 4); both work here."""

    def __init__(self, model_name: str = "roberta-large-mnli", device: str | None = None, batch_size: int = 16):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).to(self.device).eval()
        lab = {v.lower(): k for k, v in self.model.config.id2label.items()}
        self.i_ent = lab.get("entailment", 2)
        self.i_con = lab.get("contradiction", 0)
        self.bs = batch_size

    def probs(self, premises, hypotheses):
        """Return [N, 3] array of (contradiction, neutral, entailment) probabilities."""
        out = []
        for i in range(0, len(premises), self.bs):
            enc = self.tok(list(premises[i:i + self.bs]), list(hypotheses[i:i + self.bs]), return_tensors="pt",
                           truncation=True, max_length=512, padding=True).to(self.device)
            with self.torch.no_grad():
                p = self.torch.softmax(self.model(**enc).logits.float(), -1).cpu().numpy()
            i_neu = 3 - self.i_ent - self.i_con
            out.append(p[:, [self.i_con, i_neu, self.i_ent]])
        return np.concatenate(out, 0) if out else np.zeros((0, 3))

    def bidirectional(self, a, b):
        fwd = self.probs(a, b)[:, 2]
        bwd = self.probs(b, a)[:, 2]
        return np.minimum(fwd, bwd)


def semantic_clusters(answers, nli: NLI, tau: float = 0.75):
    """Greedy bidirectional-entailment clustering (Kuhn et al., 2023) used in Sec. 5.3."""
    clusters = []
    for a in answers:
        placed = False
        for c in clusters:
            if nli.bidirectional([c[0]], [a])[0] >= tau:
                c.append(a)
                placed = True
                break
        if not placed:
            clusters.append([a])
    return clusters


def similarity_stats(gt: str, texts, embedder):
    """Cosine similarity, Euclidean distance (unit vectors) and ROUGE-1 F1 to the ground truth."""
    from rouge_score import rouge_scorer
    sc = rouge_scorer.RougeScorer(["rouge1"], use_stemmer=True)
    e = embedder.encode([gt] + list(texts), normalize_embeddings=True)
    cos = e[1:] @ e[0]
    euc = np.linalg.norm(e[1:] - e[0], axis=1)
    r1 = np.array([sc.score(gt, t)["rouge1"].fmeasure for t in texts])
    return cos, euc, r1


def main(argv=None):
    """Add bidirectional entailment scores between hallucinated answer and ground truth."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="pqa_labeled")
    ap.add_argument("--data-path", default=None)
    ap.add_argument("--nli", default="roberta-large-mnli")
    ap.add_argument("--tau", type=float, default=0.75)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    import pandas as pd
    from .data import load_medhallu
    s = load_medhallu(args.split, path=args.data_path)
    nli = NLI(args.nli)
    score = nli.bidirectional([x.hallucinated for x in s], [x.ground_truth for x in s])
    df = pd.DataFrame(dict(id=[x.id for x in s], difficulty=[x.difficulty for x in s], bidir_entail=score,
                           equivalent=score >= args.tau))
    df.to_csv(args.out, index=False)
    print(df.groupby("difficulty")[["bidir_entail", "equivalent"]].mean())


if __name__ == "__main__":
    main()
