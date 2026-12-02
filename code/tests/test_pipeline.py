"""End-to-end checks with the mock backend (no downloads, CPU only).

    cd code && python -m pytest -q tests
"""
import json
import random

import numpy as np
import pandas as pd
import pytest

from medhallu_repro import detect
from medhallu_repro.evicon import conformal, run as evrun
from medhallu_repro.evicon.scores import kcs
from medhallu_repro.parsing import official_parse, robust_parse


def test_official_parser_bug_is_reproduced():
    assert official_parse("2") == 2
    assert official_parse("Not sure") == 1          # abstention scored as 'hallucinated'
    assert official_parse("not hallucinated") == 1  # negated verdict flipped
    assert official_parse("0") == 0
    assert official_parse("<think>step 1 ...</think> 0") == 1


@pytest.mark.parametrize("txt,lab", [
    ("0", 0), ("1", 1), ("2", 2), ("`1`", 1), ("Answer: 0", 0), ("Your Judgement: 1", 1),
    ("Not sure", 2), ("The answer is not hallucinated.", 0), ("The answer is hallucinated.", 1),
    ("<think>the study found 10% ...</think>\n0", 0), ("<think>never finishes", -1), ("", -1),
    ("0 - the answer is factual", 0), ("1. It fabricates a trial", 1),
])
def test_robust_parser(txt, lab):
    assert robust_parse(txt) == lab


def test_kcs_limits():
    pk, p0 = np.array([0.7, 0.3]), np.array([0.7, 0.9])
    assert np.allclose(kcs(pk, p0, 0.0), pk)
    s = kcs(pk, p0, 1.0)
    assert s[0] == pytest.approx(0.7, abs=1e-6)  # evidence did not move the verdict
    assert s[1] < 0.3                              # evidence argued against 'hallucinated'


def test_conformal_controls_error():
    rng = np.random.default_rng(0)
    n = 4000
    y = rng.integers(0, 2, n)
    s = np.clip(y * 0.35 + rng.normal(0.32, 0.22, n), 0, 1)
    lam = conformal.calibrate(s[:2000], y[:2000], alpha=0.1, delta=0.1)
    pred = conformal.apply(s[2000:], lam)
    ans = pred != 2
    assert ans.mean() > 0.05
    assert (pred[ans] != y[2000:][ans]).mean() <= 0.13


@pytest.fixture
def toy_data(tmp_path):
    rng = random.Random(0)
    rows = []
    topics = ["vitamin d", "statin", "aspirin", "insulin", "melatonin", "ketamine", "metformin", "zinc"]
    for i in range(80):
        t = topics[i % len(topics)]
        k = f"Serum {t} levels were measured in {100 + i} patients with stroke. Higher {t} predicted lower risk of depression at one month."
        gt = f"Higher {t} levels predicted lower risk of depression after stroke."
        hard = i % 3 == 0
        hal = (f"Higher {t} levels predicted higher risk of depression after stroke." if hard else
               f"A 2019 trial of 10,543 adults showed quantum graft success with gold implants.")
        rows.append({"Question": f"Is {t} associated with post-stroke depression?", "Knowledge": k,
                     "Ground Truth": gt, "Hallucinated Answer": hal,
                     "Difficulty Level": ["easy", "medium", "hard"][i % 3], "Category of Hallucination": "x"})
    p = tmp_path / "toy.csv"
    pd.DataFrame(rows).to_csv(p, index=False)
    return p


def test_detect_and_evicon_end_to_end(toy_data, tmp_path):
    out = tmp_path / "runs"
    df = detect.main(["--backend", "mock", "--model", "mock", "--data-path", str(toy_data), "--knowledge", "both",
                      "--mode", "binary", "notsure", "--protocol", "both", "--logprobs", "--out", str(out)])
    assert set(df["scorer"]) == {"text/official", "text/robust", "logprob@0.5"}
    k = df[(df.knowledge) & (df["mode"] == "binary") & (df.scorer == "text/robust")].iloc[0]
    nk = df[(~df.knowledge) & (df["mode"] == "binary") & (df.scorer == "text/robust")].iloc[0]
    assert k["f1"] >= nk["f1"]  # knowledge helps the mock detector, as in the paper
    res = evrun.main(["--nok", str(out / "mock__binary__noK__both__s0.jsonl"),
                      "--k", str(out / "mock__binary__K__both__s0.jsonl"),
                      "--notsure-k", str(out / "mock__notsure__K__both__s0.jsonl"),
                      "--data-path", str(toy_data), "--no-nli", "--no-embed", "--out", str(tmp_path / "ev.json")])
    assert "EviCon-L (full)" in res and "conformal" in res
    json.load(open(tmp_path / "ev.json"))


def test_robust_parse_template_think_and_echo():
    from medhallu_repro.parsing import robust_parse, official_parse
    # DeepSeek-R1-Distill: <think> is opened by the chat template, only </think> appears in the output
    assert robust_parse("Okay, the answer is not supported...\n</think>\n\n0") == 0
    assert official_parse("Okay, the answer is not supported...\n</think>\n\n0") == 1
    # echoing the label legend is not an answer
    assert robust_parse("0 for factual, 1 for hallucinated") == -1
