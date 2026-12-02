"""Re-score saved per-judgement outputs with the current parsers and rebuild metrics.csv.

The raw responses are stored, so parser fixes never require re-running a model.

    python scripts/rescore.py ../results/gpu_pqa_labeled/paper_protocol
"""
import glob
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from medhallu_repro.detect import summarise  # noqa: E402
from medhallu_repro.parsing import official_parse, robust_parse  # noqa: E402

MODEL_IDS = {}


def main(d):
    rows = []
    old = pd.read_csv(Path(d) / "metrics.csv") if (Path(d) / "metrics.csv").exists() else pd.DataFrame()
    for f in sorted(glob.glob(str(Path(d) / "*__s*.jsonl"))):
        if f.endswith(".partial.jsonl"):
            continue
        tag = Path(f).stem
        short, mode, k, protocol, seed = tag.split("__")
        recs = [json.loads(l) for l in open(f)]
        for r in recs:
            r["pred_official"] = official_parse(r["response"])
            r["pred_robust"] = robust_parse(r["response"], allow_notsure=(mode == "notsure"))
        with open(f, "w") as fh:
            for r in recs:
                fh.write(json.dumps(r) + "\n")
        model = short
        if len(old):
            m = old[old.model.str.endswith("/" + short) | (old.model == short)]
            if len(m):
                model = m.model.iloc[0]
        secs = 0.0
        rows += summarise(recs, model, k == "K", mode, protocol, int(seed[1:]), secs)
    pd.DataFrame(rows).to_csv(Path(d) / "metrics.csv", index=False)
    print(f"rescored {len(rows)} rows in {d}")


if __name__ == "__main__":
    for d in sys.argv[1:]:
        main(d)
