"""Answer-only shortcut detectors.

A detector that never sees the question or the evidence cannot know whether an answer is
hallucinated; whatever AUROC it reaches is a property of how the benchmark was built.
"""
from __future__ import annotations

import re

import numpy as np

# Register cues. Hedges and first-person reporting are typical of abstract conclusions written by
# the study authors; boosters are typical of the LLM-written hallucinations.
HEDGES = r"\b(may|might|could|suggests?|suggested|possibly|appears?|likely|unlikely|potential(?:ly)?|indicates?|seems?)\b"
FIRST_PERSON = r"\b(we|our|us)\b"
REPORTING = r"\b(this study|the present study|these (?:results|findings|data)|our (?:results|findings|data)|further (?:studies|research))\b"
BOOSTERS = r"\b(significantly|significant|crucial|essential|primarily|predominantly|directly|enhances?|exacerbates?|rather than|instead|due to|inversely|particularly)\b"
_PATTERNS = dict(hedge=HEDGES, first_person=FIRST_PERSON, reporting=REPORTING, booster=BOOSTERS)


def style_counts(text: str) -> dict:
    t = text.lower()
    n = max(1, len(t.split()))
    out = {k: len(re.findall(p, t)) for k, p in _PATTERNS.items()}
    out["n_words"] = n
    out["hedge_rate"] = out["hedge"] / n
    out["booster_rate"] = out["booster"] / n
    return out


def style_matrix(texts) -> np.ndarray:
    rows = [style_counts(t) for t in texts]
    keys = ["hedge", "first_person", "reporting", "booster", "hedge_rate", "booster_rate"]
    X = np.array([[r[k] for k in keys] + [np.log1p(r["n_words"])] for r in rows], float)
    return X


class ShortcutDetector:
    """kind='tfidf'  word 1-2 gram TF-IDF + logistic regression on the answer text only.
    kind='lexicon'   7 interpretable register features (hedges, boosters, first person, length).
    kind='length'    log word count only."""

    def __init__(self, kind: str = "tfidf", C: float = 4.0):
        self.kind, self.C = kind, C

    def _X(self, texts, fit=False):
        if self.kind == "tfidf":
            if fit:
                from sklearn.feature_extraction.text import TfidfVectorizer
                self.vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True)
                return self.vec.fit_transform(texts)
            return self.vec.transform(texts)
        X = style_matrix(texts)
        return X[:, -1:] if self.kind == "length" else X

    def fit(self, texts, labels):
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        X = self._X(list(texts), fit=True)
        clf = LogisticRegression(C=self.C, max_iter=3000)
        self.clf = clf if self.kind == "tfidf" else make_pipeline(StandardScaler(), clf)
        self.clf.fit(X, np.asarray(labels, int))
        return self

    def predict_proba(self, texts) -> np.ndarray:
        return self.clf.predict_proba(self._X(list(texts)))[:, 1]

    def top_cues(self, k: int = 20):
        if self.kind != "tfidf":
            return None
        names = np.array(self.vec.get_feature_names_out())
        c = self.clf.coef_[0]
        o = np.argsort(c)
        return dict(factual=list(names[o[:k]]), hallucinated=list(names[o[::-1][:k]]))


def pairs_to_xy(samples):
    """MedHallu samples -> answer texts and labels (GT=0, hallucinated=1), GT block first."""
    texts = [s.ground_truth for s in samples] + [s.hallucinated for s in samples]
    y = np.r_[np.zeros(len(samples), int), np.ones(len(samples), int)]
    return texts, y


def pairwise_accuracy(scores, n_pairs: int) -> float:
    """Fraction of questions where the hallucinated answer gets the higher score (GT block first)."""
    s = np.asarray(scores, float)
    return float((s[n_pairs:] > s[:n_pairs]).mean())


def style_congruence(shortcut_scores, labels, margin: float = 0.0) -> np.ndarray:
    """+1 where the shortcut points to the true label, -1 where it points the wrong way, 0 near 0.5.
    Detector accuracy on the -1 slice tells whether it checks content or follows style."""
    s = np.asarray(shortcut_scores, float) - 0.5
    y = np.asarray(labels, int) * 2 - 1
    out = np.sign(s * y).astype(int)
    out[np.abs(s) <= margin] = 0
    return out
