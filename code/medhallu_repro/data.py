"""Data loading for MedHallu and its PubMedQA source."""
from __future__ import annotations

import ast
import json
import random
from dataclasses import dataclass, field, asdict
from pathlib import Path

HF_DATASET = "UTAustin-AIHealth/MedHallu"


@dataclass
class Sample:
    id: str
    question: str
    knowledge: str
    ground_truth: str
    hallucinated: str
    difficulty: str            # easy / medium / hard
    category: str = ""
    meta: dict = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)


def knowledge_to_text(k) -> str:
    """MedHallu stores knowledge as a list of abstract sentences (sometimes stringified,
    sometimes a dict with a 'contexts' key as in PubMedQA)."""
    if k is None:
        return ""
    if isinstance(k, str):
        s = k.strip()
        if s[:1] in "[{":
            try:
                k = ast.literal_eval(s)
            except (ValueError, SyntaxError):
                return s
        else:
            return s
    if isinstance(k, dict):
        k = k.get("contexts", k.get("CONTEXTS", list(k.values())))
    if isinstance(k, (list, tuple)):
        return " ".join(str(x) for x in k)
    try:  # numpy arrays from parquet
        return " ".join(str(x) for x in list(k))
    except TypeError:
        return str(k)


def _norm(name: str) -> str:
    return name.strip().lower().replace(" ", "_")


_ALIASES = {
    "question": ["question"],
    "knowledge": ["knowledge", "context", "contexts"],
    "ground_truth": ["ground_truth", "groundtruth", "long_answer", "answer"],
    "hallucinated": ["hallucinated_answer", "least_similar_answer", "hallucinated"],
    "difficulty": ["difficulty_level", "final_difficulty_level", "difficulty"],
    "category": ["category_of_hallucination", "category", "hallucination_category"],
}


def _rows_to_samples(rows, prefix: str):
    out = []
    for i, r in enumerate(rows):
        nr = {_norm(k): v for k, v in r.items()}
        get = {}
        for key, names in _ALIASES.items():
            get[key] = next((nr[n] for n in names if n in nr and nr[n] is not None), "")
        out.append(Sample(
            id=f"{prefix}-{i}",
            question=str(get["question"]),
            knowledge=knowledge_to_text(get["knowledge"]),
            ground_truth=str(get["ground_truth"]),
            hallucinated=str(get["hallucinated"]),
            difficulty=str(get["difficulty"]).strip().lower(),
            category=str(get["category"]),
        ))
    return out


def load_medhallu(split: str = "pqa_labeled", path: str | None = None, max_samples: int | None = None):
    """Load MedHallu.

    split: 'pqa_labeled' (1k), 'pqa_artificial' (9k) or 'all' (10k).
    path: optional local csv / jsonl / parquet (e.g. our regenerated dataset).
    """
    if path:
        p = Path(path)
        import pandas as pd
        if p.suffix == ".csv":
            df = pd.read_csv(p)
        elif p.suffix in (".jsonl", ".json"):
            df = pd.read_json(p, lines=p.suffix == ".jsonl")
        else:
            df = pd.read_parquet(p)
        samples = _rows_to_samples(df.to_dict("records"), p.stem)
    else:
        from datasets import load_dataset
        splits = ["pqa_labeled", "pqa_artificial"] if split == "all" else [split]
        samples = []
        for s in splits:
            ds = load_dataset(HF_DATASET, s, split="train")
            samples += _rows_to_samples(ds, s)
    if max_samples:
        samples = samples[:max_samples]
    return samples


def load_pubmedqa_labeled(path: str):
    """Original PubMedQA expert-labelled split (ori_pqal.json, 1000 questions)."""
    d = json.load(open(path))
    rows = []
    for pmid, r in d.items():
        rows.append(dict(id=pmid, question=r["QUESTION"], knowledge=knowledge_to_text(r["CONTEXTS"]),
                         ground_truth=r["LONG_ANSWER"], final_decision=r["final_decision"],
                         meshes=r.get("MESHES", [])))
    return rows


def make_judgements(samples, protocol: str = "random", seed: int = 0):
    """Turn (GT, hallucinated) pairs into single-answer judgements.

    protocol='random' reproduces the released script (one coin flip per question, label 1 means
    the shown answer is hallucinated), but with a fixed seed. protocol='both' shows both answers,
    giving a balanced set of 2N judgements and removing coin-flip variance.
    """
    rng = random.Random(seed)
    items = []
    for s in samples:
        if protocol == "both":
            choices = [0, 1]
        else:
            choices = [rng.randint(0, 1)]
        for c in choices:
            items.append(dict(id=s.id, answer=s.hallucinated if c else s.ground_truth, label=c,
                              question=s.question, knowledge=s.knowledge, difficulty=s.difficulty,
                              category=s.category))
    return items
