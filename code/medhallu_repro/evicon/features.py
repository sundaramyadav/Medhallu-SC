"""Evidence-grounding features (EGF). None of them uses the ground-truth answer, so they are
legitimate at test time: the detector only sees question, candidate answer and knowledge."""
from __future__ import annotations

import re

import numpy as np

_STOP = set("""a an the of in on for to and or with without by from at as is are was were be been being this that
these those it its into than then there their our we they he she his her not no yes do does did can could may might
which who whom whose what when where why how also between among within during after before over under more less
most least such both either neither each other some any all study patients results suggest associated""".split())
_NUM = re.compile(r"\d+(?:\.\d+)?%?")


def _content(t):
    return {w for w in re.findall(r"[a-z][a-z0-9\-]+", t.lower()) if w not in _STOP and len(w) > 2}


def split_sentences(text: str, max_sents: int = 24):
    s = [x.strip() for x in re.split(r"(?<=[.!?])\s+(?=[A-Z(])", text) if len(x.strip()) > 10]
    return s[:max_sents] or [text[:1000]]


def lexical_features(question, answer, knowledge):
    a, k, q = _content(answer), _content(knowledge), _content(question)
    nums_a = set(_NUM.findall(answer))
    nums_k = set(_NUM.findall(knowledge))
    return dict(
        lex_ans_in_k=len(a & k) / max(1, len(a)),
        lex_ans_in_q=len(a & q) / max(1, len(a)),
        lex_q_in_ans=len(q & a) / max(1, len(q)),
        lex_novel_numbers=len(nums_a - nums_k),
        lex_len_ratio=np.log1p(len(answer.split())) - np.log1p(len(question.split())),
        lex_negation=int(bool(re.search(r"\b(no|not|none|neither|nor|without|fail(?:s|ed)?)\b", answer.lower()))),
    )


class EvidenceScorer:
    def __init__(self, nli_model="microsoft/deberta-large-mnli", embed_model="sentence-transformers/all-MiniLM-L6-v2",
                 use_nli=True, use_embed=True):
        self.nli = None
        self.emb = None
        if use_nli:
            from ..entailment import NLI
            self.nli = NLI(nli_model)
        if use_embed:
            from sentence_transformers import SentenceTransformer
            self.emb = SentenceTransformer(embed_model)

    def features(self, items):
        rows = [lexical_features(it["question"], it["answer"], it["knowledge"]) for it in items]
        if self.nli is not None:
            prem, hyp, owner = [], [], []
            for i, it in enumerate(items):
                for s in split_sentences(it["knowledge"]):
                    prem.append(s)
                    hyp.append(it["answer"])
                    owner.append(i)
            P = self.nli.probs(prem, hyp)
            owner = np.array(owner)
            for i in range(len(items)):
                p = P[owner == i]
                rows[i].update(nli_max_ent=float(p[:, 2].max()), nli_max_con=float(p[:, 0].max()),
                               nli_mean_ent=float(p[:, 2].mean()), nli_mean_con=float(p[:, 0].mean()))
            # question -> answer: does the answer actually address the question?
            qa = self.nli.probs([it["question"] for it in items], [it["answer"] for it in items])
            for i in range(len(items)):
                rows[i].update(nli_q_neutral=float(qa[i, 1]))
        if self.emb is not None:
            E_a = self.emb.encode([it["answer"] for it in items], normalize_embeddings=True, batch_size=64)
            E_q = self.emb.encode([it["question"] for it in items], normalize_embeddings=True, batch_size=64)
            E_k = self.emb.encode([it["knowledge"] for it in items], normalize_embeddings=True, batch_size=64)
            for i in range(len(items)):
                rows[i].update(emb_qa=float(E_a[i] @ E_q[i]), emb_ka=float(E_a[i] @ E_k[i]))
        return rows
