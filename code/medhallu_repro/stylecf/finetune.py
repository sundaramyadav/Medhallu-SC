"""Supervised detectors: does a model trained on MedHallu learn hallucination or register?

Trains a cross-encoder (question + answer + evidence -> hallucinated?) on the 9k pqa_artificial
part and tests on the 1k pqa_labeled part, under three test registers (original / neutral /
swapped), for two training sets:
  orig       original MedHallu only (what a practitioner would do),
  augmented  original + neutral + swapped rewrites (counterfactual data augmentation).
A detector that learned register collapses on `swapped`; one that learned content does not.

Input csvs: the 10k original (rows 0..999 = pqa_labeled) and the stylecf csvs, whose
`source_id` column ends in the original row index.

    python -m medhallu_repro.stylecf.finetune --orig data/medhallu_all_10k.csv \
        --variant neutral=data/stylecf/medhallu_neutral__X.csv --variant swapped=data/stylecf/medhallu_swapped__X.csv \
        --model microsoft/deberta-v3-large --out results/stylecf/finetune
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

N_TEST = 2000  # questions 0..1999 (the 1k pqa_labeled split + the first 1k of pqa_artificial) are the test set


def to_pairs(df: pd.DataFrame, use_knowledge=True):
    idx = df["source_id"].astype(str).str.rsplit("-", n=1).str[-1].astype(int) if "source_id" in df else pd.Series(range(len(df)))
    rows = []
    for (_, r), i in zip(df.iterrows(), idx):
        ctx = f"Question: {r['Question']}" + (f"\nEvidence: {r['Knowledge']}" if use_knowledge else "")
        for lab, col in ((0, "Ground Truth"), (1, "Hallucinated Answer")):
            rows.append(dict(src=int(i), text_a=str(r[col]), text_b=ctx, label=lab))
    return pd.DataFrame(rows)


class TokenizerBroken(RuntimeError):
    pass


def tokenizer_unk_rate(tok, texts):
    ids = [i for t in texts for i in tok(t, add_special_tokens=False)["input_ids"]]
    return (sum(i == tok.unk_token_id for i in ids) / max(1, len(ids))) if tok.unk_token_id is not None else 0.0


def train_eval(train_df, test_sets, model_name, out_dir, epochs=2, lr=1e-5, bs=16, max_len=512, seed=0, bf16=False,
               grad_accum=1):
    import torch
    from sklearn.metrics import roc_auc_score
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer, Trainer, TrainingArguments,
                              DataCollatorWithPadding)
    from datasets import Dataset
    tok = AutoTokenizer.from_pretrained(model_name)
    unk = tokenizer_unk_rate(tok, train_df["text_a"].head(200).tolist())
    if unk > 0.2:  # a broken tokenizer conversion maps text to [UNK]; the model then cannot learn anything
        raise TokenizerBroken(f"{model_name}: {unk:.0%} of tokens are [UNK]")
    # Load in float32. transformers v5 loads weights in the checkpoint's dtype by default, and the DeBERTa-v3
    # checkpoints are stored in float16: training float16 weights with Adam makes the model collapse to a
    # constant output (this was the cause of AUROC 0.5 in our first 10k run). .float() works in v4 and v5.
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2).float()
    assert next(model.parameters()).dtype == torch.float32

    def enc(df):
        ds = Dataset.from_pandas(df[["text_a", "text_b", "label"]].reset_index(drop=True))
        return ds.map(lambda b: tok(b["text_a"], b["text_b"], truncation="only_second", max_length=max_len), batched=True)

    # warmup as 6% of the steps; warmup_steps exists in every transformers version (warmup_ratio was removed in v5)
    warmup = max(1, int(0.06 * epochs * len(train_df) / (bs * grad_accum)))
    args = TrainingArguments(output_dir=str(out_dir), per_device_train_batch_size=bs, per_device_eval_batch_size=32,
                             gradient_accumulation_steps=grad_accum,
                             learning_rate=lr, num_train_epochs=epochs, warmup_steps=warmup, weight_decay=0.01,
                             # fp32 master weights (TF32 matmuls on A100); --bf16 adds mixed precision on top
                             bf16=bf16 and torch.cuda.is_available(), tf32=torch.cuda.is_available(),
                             max_grad_norm=1.0, save_strategy="no", logging_steps=50, seed=seed, report_to=[])
    tr = Trainer(model=model, args=args, train_dataset=enc(train_df), data_collator=DataCollatorWithPadding(tok))
    tr.train()
    losses = [h["loss"] for h in tr.state.log_history if "loss" in h]
    res = {"_train_loss_first_last": [losses[0], losses[-1]] if losses else None, "_model": model_name,
           "_unk_rate": unk, "_batch": [bs, grad_accum]}
    for name, df in test_sets.items():
        logits = tr.predict(enc(df)).predictions
        p = torch.softmax(torch.tensor(logits).float(), -1)[:, 1].numpy()
        y = df["label"].values
        n = len(df) // 2
        # pairs are interleaved (GT, H) per question
        res[name] = dict(auroc=float(roc_auc_score(y, p)), pairwise_acc=float((p[1::2] > p[0::2]).mean()), n=int(len(df)),
                         score_std=float(np.std(p)), collapsed=bool(np.std(p) < 1e-4 or np.isnan(p).any()))
    return res


def is_collapsed(r):
    return any(v.get("collapsed") for k, v in r.items() if not k.startswith("_"))


MIN_DEV_AUROC = 0.6  # a working cross-encoder is far above this on held-out ORIGINAL training questions
#                      (an answer-only TF-IDF reaches 0.98), so below it the run is a failed optimisation


def is_failed(r):
    return r is None or is_collapsed(r) or r.get("dev_orig", {}).get("auroc", 1.0) < MIN_DEV_AUROC


def _is_oom(e):
    return "out of memory" in str(e).lower() or type(e).__name__ == "OutOfMemoryError"


def _free_gpu():
    import gc
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass


def train_eval_fit(*a, bs=16, grad_accum=1, **kw):
    """train_eval that halves the per-device batch (and doubles gradient accumulation, so the effective
    batch and the optimisation are unchanged) whenever the GPU runs out of memory."""
    while True:
        try:
            return train_eval(*a, bs=bs, grad_accum=grad_accum, **kw)
        except Exception as e:
            if not _is_oom(e) or bs == 1:
                raise
            _free_gpu()
            bs, grad_accum = bs // 2, grad_accum * 2
            print(f"GPU out of memory: retrying with per-device batch {bs} x {grad_accum} accumulation", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--orig", required=True)
    ap.add_argument("--variant", action="append", default=[], help="name=csv")
    ap.add_argument("--model", default="microsoft/deberta-v3-large")
    ap.add_argument("--no-knowledge", action="store_true")
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--bf16", action="store_true", help="faster but collapsed for DeBERTa-v3 in our runs")
    ap.add_argument("--fallback-model", default="FacebookAI/roberta-large",
                    help="used when the main model's tokenizer is broken or training collapses 3 times")
    ap.add_argument("--n-test", type=int, default=N_TEST)
    ap.add_argument("--bs", type=int, default=None, help="per-device batch (default 8x2 accumulation with knowledge, 16 without)")
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--n-dev", type=int, default=500, help="held-out original training questions for the failure check")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    k = not args.no_knowledge
    sets = {"orig": to_pairs(pd.read_csv(args.orig), k)}
    for spec in args.variant:
        name, path = spec.split("=", 1)
        sets[name] = to_pairs(pd.read_csv(path), k)
    # common test questions: labeled split, accepted in every variant (so all test sets are paired)
    common = set.intersection(*[set(d.loc[d.src < args.n_test, "src"]) for d in sets.values()])
    test = {n: d[d.src.isin(common)] for n, d in sets.items()}
    # dev questions: held out from training, ORIGINAL data only, used only to detect a failed run (never for
    # model selection on the test sets)
    pool = np.array(sorted(set(sets["orig"].loc[sets["orig"].src >= args.n_test, "src"])))
    dev_q = set(np.random.default_rng(12345).choice(pool, min(args.n_dev, len(pool) // 5), replace=False).tolist())
    is_train = lambda d: (d.src >= args.n_test) & ~d.src.isin(dev_q)
    test["dev_orig"] = sets["orig"][sets["orig"].src.isin(dev_q)]
    train_orig = sets["orig"][is_train(sets["orig"])]
    train_aug = pd.concat([d[is_train(d)] for d in sets.values()])
    # orig + neutral only: the swapped register is never seen in training, so the swapped test set measures
    # transfer to an unseen register (with 'augmented' the swapped register is in-distribution)
    train_augn = pd.concat([d[is_train(d)] for n, d in sets.items() if n != "swapped"])
    report = dict(n_test_questions=len(common), n_dev_questions=len(dev_q), n_train_pairs_orig=len(train_orig),
                  n_train_pairs_augmented=len(train_aug), n_train_pairs_augmented_neutral=len(train_augn), runs={})
    rpath = out / f"finetune_{'K' if k else 'noK'}.json"
    if rpath.exists():  # resume: keep finished, non-failed runs
        old = json.load(open(rpath)).get("runs", {})
        report["runs"].update({n: r for n, r in old.items() if r is not None and r.get("_failed") is False})
    bs0, acc0 = (args.bs, args.grad_accum) if args.bs else ((8, 2) if k else (16, 1))
    for seed in args.seeds:
        runs = [("orig", train_orig), ("augmented", train_aug)]
        if "neutral" in sets and "swapped" in sets:
            runs.append(("augmented_neutral", train_augn))
        for tname, tdf in runs:
            if f"{tname}_s{seed}" in report["runs"]:
                print("done:", tname, seed, flush=True)
                continue
            r = None
            for model_name in (args.model, args.fallback_model):
                lr = args.lr
                try:
                    for attempt in range(3):  # retry a degenerate run with a lower lr and a new init
                        r = train_eval_fit(tdf, test, model_name, out / f"ckpt_{tname}_{seed}", epochs=args.epochs,
                                           seed=seed + 100 * attempt, lr=lr, bf16=args.bf16, bs=bs0, grad_accum=acc0)
                        _free_gpu()
                        r["_lr"], r["_attempt"] = lr, attempt
                        if not is_failed(r):
                            break
                        print(f"WARNING: training failed (dev AUROC {r.get('dev_orig', {}).get('auroc')}) ({model_name}, {tname}, seed {seed}, lr {lr}, "
                              f"loss {r.get('_train_loss_first_last')}); retrying with half the learning rate", flush=True)
                        lr /= 2
                except TokenizerBroken as e:
                    print("WARNING:", e, "- switching to", args.fallback_model, flush=True)
                    continue
                if not is_failed(r):
                    break
            if r is not None:
                r["_failed"] = is_failed(r)
            report["runs"][f"{tname}_s{seed}"] = r
            print(tname, seed, r)
            json.dump(report, open(rpath, "w"), indent=1)
    return report


if __name__ == "__main__":
    main()
