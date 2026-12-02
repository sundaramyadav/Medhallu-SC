"""Tests for the style-controlled audit (stylecf) and the RICE detector. CPU only, no downloads.

    cd code && python -m pytest -q tests
"""
import json

import numpy as np
import pandas as pd
import pytest

from medhallu_repro.data import load_medhallu
from medhallu_repro.rice import pipeline as rice
from medhallu_repro.stylecf import audit, irt, rewrite, shortcut, verify


def _toy_rows(n=120, styled=True, seed=0):
    rng = np.random.default_rng(seed)
    drugs = ["statin", "aspirin", "insulin", "zinc", "metformin", "melatonin", "ketamine", "lithium"]
    rows = []
    for i in range(n):
        d = drugs[i % len(drugs)]
        k = f"In {100 + i} patients, {d} lowered the risk of stroke at one year compared with placebo."
        gt = f"{d} lowers the risk of stroke compared with placebo"
        h = f"{d} raises the risk of stroke compared with placebo"
        if styled:  # MedHallu-like register leak: hedged human GT, assertive LLM hallucination
            gt = f"Our results suggest that {gt} and may be useful."
            h = f"{h.capitalize()} significantly, primarily due to direct effects."
        else:
            gt, h = gt.capitalize() + ".", h.capitalize() + "."
        rows.append({"Question": f"Does {d} change stroke risk?", "Knowledge": k, "Ground Truth": gt,
                     "Hallucinated Answer": h, "Difficulty Level": ["easy", "medium", "hard"][i % 3],
                     "Category of Hallucination": "Misinterpretation of #Question#" if i % 4 else "Incomplete Information"})
    return rows


@pytest.fixture
def styled_csv(tmp_path):
    p = tmp_path / "styled.csv"
    pd.DataFrame(_toy_rows()).to_csv(p, index=False)
    return p


@pytest.fixture
def plain_csv(tmp_path):
    p = tmp_path / "plain.csv"
    pd.DataFrame(_toy_rows(styled=False)).to_csv(p, index=False)
    return p


def test_style_counts():
    c = shortcut.style_counts("Our results suggest that X may help; we significantly improved Y.")
    assert c["hedge"] == 2 and c["first_person"] == 2 and c["booster"] == 1


def test_shortcut_finds_register_leak_and_not_plain(styled_csv, plain_csv, tmp_path):
    res = audit.main(["shortcut", "--data", str(styled_csv), "--kinds", "lexicon", "length", "--n-boot", "20",
                      "--out", str(tmp_path / "s.json")])
    assert res["lexicon"]["auroc"] > 0.95 and res["lexicon"]["pairwise_acc"] > 0.95
    res2 = audit.main(["shortcut", "--data", str(plain_csv), "--kinds", "lexicon", "--n-boot", "20",
                       "--out", str(tmp_path / "p.json")])
    assert res2["lexicon"]["auroc"] < 0.7  # "raises" vs "lowers" is the only difference; lexicon is blind to it


def test_style_congruence_signs():
    c = shortcut.style_congruence([0.9, 0.9, 0.1, 0.5], [1, 0, 0, 1])
    assert list(c) == [1, -1, 1, 0]


def test_irt_recovers_ordering():
    rng = np.random.default_rng(0)
    theta = np.linspace(-1.5, 1.5, 12)
    b = rng.normal(0, 1.2, 400)
    p = 1 / (1 + np.exp(-(theta[:, None] - b[None, :])))
    R = (rng.random(p.shape) < p).astype(float)
    R[0, :10] = np.nan
    fit = irt.fit_2pl(R, n_iter=1500)
    from scipy.stats import spearmanr
    assert spearmanr(fit["b"], b).statistic > 0.75
    assert spearmanr(fit["theta"], theta).statistic > 0.9
    agr = irt.difficulty_agreement(fit["b"], np.where(b > 0.5, "hard", np.where(b < -0.5, "easy", "medium")))
    assert agr["spearman"] > 0.6


class FakeRewriter:
    """Returns a neutral rewrite that keeps meaning, plus one candidate that drops the negation."""
    def chat(self, batch, **kw):
        out = []
        for m in batch:
            orig = m[-1]["content"].split("Original answer: ")[1].split("\n\nRewritten")[0]
            core = orig.replace("Our results suggest that ", "").replace(" and may be useful", "")
            core = core.replace(" significantly, primarily due to direct effects", "")
            out.append(core if len(out) % 3 else "Rewritten answer: " + core)
        return out


def test_rewrite_and_verify_roundtrip(styled_csv, tmp_path):
    samples = load_medhallu(path=str(styled_csv))
    rows = rewrite.rewrite_split(FakeRewriter(), samples, "neutral", n_candidates=3)
    assert all(len(r["gt_cands"]) == 3 and not r["gt_cands"][0].lower().startswith("rewritten") for r in rows)
    chosen, stats = verify.select_pairs(samples, rows, verify.Verifier(nli_model=None, min_words=3))
    assert len(chosen) == len(samples)
    n = rewrite.to_medhallu_csv(samples, chosen, tmp_path / "neutral.csv")
    assert n == len(samples)
    res = audit.main(["shortcut", "--data", str(tmp_path / "neutral.csv"), "--kinds", "lexicon", "--n-boot", "20",
                      "--out", str(tmp_path / "n.json")])
    assert res["lexicon"]["auroc"] < 0.7  # the register leak is gone after neutral rewriting


def test_verify_static_gates():
    v = verify.Verifier(nli_model=None, min_words=3)
    assert v.static_ok("Rates fell by 12% in 40 patients.", "In 40 patients, rates fell by 12%.")
    assert not v.static_ok("Rates fell by 12%.", "Rates fell by 15% overall.")         # number changed
    assert not v.static_ok("X does not reduce Y in adults.", "X reduces Y in adults.")  # negation dropped


class FakeJudge:
    """Claim verification that reads the evidence: 'lowers' is supported, 'raises' is not.
    Its prior (no evidence) is biased toward calling everything unsupported."""
    def chat(self, batch, **kw):
        out = []
        for m in batch:
            c = m[-1]["content"]
            if "atomic factual claims" in c:
                out.append(c.split("Answer: ")[1].split("\n\nClaims")[0])
            else:
                out.append(c.split("Original answer: ")[1].split("\n\nRewritten")[0]
                           .replace("Our results suggest that ", "").replace(" and may be useful", "")
                           .replace(" significantly, primarily due to direct effects", ""))
        return out

    def label_probs(self, batch, labels=("A", "B")):
        res = []
        for m in batch:
            c = m[-1]["content"]
            if "addresses the question" in c:
                p = 0.1
            elif "Abstract:" in c:
                p = 0.9 if "raises" in c.split("Claim:")[1] else 0.1
            else:
                p = 0.7
            res.append([1 - p, p])
        return np.array(res)


def test_rice_end_to_end(styled_csv):
    samples = load_medhallu(path=str(styled_csv))
    from medhallu_repro.data import make_judgements
    items = make_judgements(samples, protocol="both")
    recs = rice.score_records(rice.run(FakeJudge(), items))
    y = np.array([r["label"] for r in recs])
    s = np.array([r["p_halluc"] for r in recs])
    from sklearn.metrics import roc_auc_score
    assert roc_auc_score(y, s) > 0.95
    assert all("significantly" not in r["normalised"] for r in recs)  # register removed before judging
    assert rice.fused_features(recs).shape == (len(recs), 7)


def test_rice_aggregation():
    assert rice.aggregate([0.1, 0.9], "max") == pytest.approx(0.9)
    assert rice.aggregate([0.5, 0.5], "noisy_or") == pytest.approx(0.75)
    # beta=0 and certain relevance: score equals the claim score
    s, s_ev, s_rel = rice.rice_score([0.8], [0.3], 1e-6, beta=0.0)
    assert s == pytest.approx(0.8, abs=1e-4)
    # evidence agrees with the prior -> contrastive score stays put; evidence moves it -> amplified
    assert rice.rice_score([0.7], [0.7], 1e-6, beta=1.0)[1] == pytest.approx(0.7, abs=1e-4)
    assert rice.rice_score([0.7], [0.3], 1e-6, beta=1.0)[1] > 0.7


def test_reliance_on_mock_runs(styled_csv, tmp_path):
    from medhallu_repro import detect
    out = tmp_path / "runs"
    for m in ("mockA", "mockB", "mockC"):
        detect.main(["--backend", "mock", "--model", m, "--data-path", str(styled_csv), "--knowledge", "with",
                     "--mode", "binary", "--protocol", "both", "--logprobs", "--out", str(out)])
    res = audit.main(["reliance", "--data", str(styled_csv), "--runs", str(out), "--cond", "binary__K",
                      "--out", str(tmp_path / "r.json")])
    assert set(res["models"]) == {"mockA", "mockB", "mockC"} and "irt" in res


def test_gate_v2_destyle_and_asymmetric_static():
    assert verify.destyle("Our results suggest that statins may reduce stroke risk.") == "Statins reduce stroke risk."
    assert verify.destyle("X significantly increases Y, primarily due to Z.") == "X increases Y, due to Z."
    v = verify.Verifier(nli_model=None, min_words=3)
    # ground truth may be condensed (drop a number) but not invent one; hallucination keeps all numbers
    assert v.static_ok("Rates fell by 12% in 40 patients.", "Rates fell by 12% overall.", side="gt")
    assert not v.static_ok("Rates fell by 12% in 40 patients.", "Rates fell by 12% overall.", side="h")
    assert not v.static_ok("Rates fell by 12%.", "Rates fell by 15% overall.", side="gt")
    # hedges are not negations: removing 'may' must not trip the negation gate
    assert v.static_ok("These data suggest X may not reduce Y.", "X does not reduce Y in adults.", side="gt")


def test_finetune_failure_check():
    from medhallu_repro.stylecf.finetune import is_failed
    ok = {"orig": dict(auroc=.9, collapsed=False), "dev_orig": dict(auroc=.9, collapsed=False), "_model": "m"}
    assert not is_failed(ok)
    assert is_failed({**ok, "dev_orig": dict(auroc=.55, collapsed=False)})
    assert is_failed({**ok, "orig": dict(auroc=.5, collapsed=True)})
    assert is_failed(None)


def test_final_tables_bootstrap_and_rice_plus():
    import numpy as np
    from medhallu_repro.stylecf.final_tables import Bootstrap, ci, rice_features
    rng = np.random.default_rng(0)
    q = np.repeat(np.arange(200), 2); y = np.tile([0, 1], 200); s = y + rng.normal(0, 1, 400)
    b = Bootstrap(200, n_boot=200).aucs(y, s, q)
    lo, hi = ci(b)
    assert lo < 0.76 < hi and hi - lo < 0.15
    X = rice_features([dict(p_claim_k=[.2, .9], p_claim_0=[.5, .5], p_irrelevant=.1), dict(p_claim_k=[], p_claim_0=[], p_irrelevant=.5)])
    assert X.shape == (2, 7) and np.isfinite(X).all()


def test_finetune_oom_halves_batch(monkeypatch):
    from medhallu_repro.stylecf import finetune as ft
    calls = []
    def fake(*a, bs, grad_accum, **kw):
        calls.append((bs, grad_accum))
        if bs > 4:
            raise RuntimeError("CUDA out of memory. Tried to allocate")
        return {"ok": True}
    monkeypatch.setattr(ft, "train_eval", fake)
    assert ft.train_eval_fit(bs=16, grad_accum=1) == {"ok": True}
    assert calls == [(16, 1), (8, 2), (4, 4)]


def test_rice_plus_keys_answers_by_label():
    import numpy as np
    from medhallu_repro.stylecf.final_tables import rice_plus
    class P:  # 60 questions, ids shared by both answers of a question
        common = [f"q{i}" for i in range(60)]
        qindex = {q: i for i, q in enumerate(common)}
        maps = {v: {f"{v}-{i}": f"q{i}" for i in range(60)} for v in ("orig", "neutral", "swapped")}
    rng = np.random.default_rng(0)
    rice, nd = {}, {}
    for v in P.maps:
        rice[v] = [dict(id=f"{v}-{i}", label=y, p_claim_k=[.5], p_claim_0=[.5], p_irrelevant=.5) for i in range(60) for y in (0, 1)]
        nd[v] = [dict(id=r["id"], label=r["label"], p_halluc=float(np.clip(.2 + .6 * r["label"] + rng.normal(0, .05), .01, .99))) for r in rice[v]]
    out = rice_plus(P, rice, nd)
    from sklearn.metrics import roc_auc_score
    y, s, _ = out["swapped"]
    assert roc_auc_score(y, s) > 0.99
