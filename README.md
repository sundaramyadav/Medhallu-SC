# Style, Not Substance: Auditing MedHallu and Detecting Medical Hallucinations Robustly

**Authors:** Sundaram Yadav, Sarocha Jetawatthana, Kumar Mahat, Hoang Nguyen, Cameron Williams.

**Selected paper:** S. Pandit et al., "MedHallu: A Comprehensive Benchmark for Detecting Medical
Hallucinations in Large Language Models," EMNLP 2025 (arXiv:2502.14302). A copy is in
`paper/Pandit2025_MedHallu_EMNLP.pdf`. Official code and data: https://medhallu.github.io/

This README explains what is in the archive and how to reproduce every experiment, from a
5-minute offline check up to the full GPU runs.

---

## 1. What the project does

1. **Reproduction.** We re-implemented the MedHallu generation and detection pipeline and re-ran
   the paper's Table 2 on all 10,000 questions with the 12 open models (binary prompt, with and
   without knowledge), plus the "not sure" prompt (Tables 4 and 5) on the 1k expert split.
   With knowledge, our F1 is within 0.018 of the paper on average (Spearman 0.95).
2. **Audit.** An answer-only TF-IDF classifier separates correct from hallucinated answers with
   AUROC 0.982, because study authors wrote every correct answer and one LLM wrote every
   hallucination. The paper's difficulty labels barely agree with IRT difficulty (Spearman 0.11).
3. **MedHallu-SC.** Style-controlled counterfactuals: both answers rewritten into one neutral
   style, or into each other's style (swapped), filtered by an NLI meaning-preservation gate.
4. **Proposed methods** (all implemented in `code/medhallu_repro/`):
   | Method | Where |
   |---|---|
   | M1 Register-normalised direct prompting | `rice/normdirect.py` |
   | M2 RICE, claim-level evidence-contrastive verification | `rice/pipeline.py`, `rice/prompts.py` |
   | M3 RICE+, fusion trained on neutral data only | `stylecf/final_tables.py` (`rice_plus`) |
   | M4 Counterfactual augmentation for a fine-tuned DeBERTa-v3-large | `stylecf/finetune.py` |
   | M5 EviCon: knowledge-contrastive score + conformal abstention | `evicon/` |
5. **Comparison with the paper's methods** (direct prompting with/without knowledge, the "not sure"
   option, general vs. medical models) with paired bootstrap confidence intervals.

Headline numbers (swapped stress test, with knowledge, same judge model):

| Judge | Paper: direct | M1 normalised | M3 RICE+ |
|---|---|---|---|
| Qwen2.5-14B | 0.919 | **0.931** | 0.907 |
| Gemma-2-9B | 0.822 | 0.903 | **0.907** |
| Llama-3.1-8B | 0.832 | 0.871 | **0.896** |

Fine-tuned DeBERTa-v3-large on swapped data: 0.799 (trained on MedHallu) vs **0.919** (with
neutral counterfactuals). Abstention: the paper's "not sure" prompt has 9% to 44% error on answered
items; conformal abstention (M5) keeps it between 6.6% and 10.3% for all 12 models.

---

## 2. Contents of the archive

| Path | Contents |
|---|---|
| `paper/` | The selected paper (PDF). |
| `data/medhallu_all_10k.csv` | MedHallu, all 10,000 items (columns: Question, Ground Truth, Hallucinated Answer, Difficulty Level, Category of Hallucination, Knowledge). Rows 0 to 999 are the `pqa_labeled` split. |
| `data/medhallu_pqa_labeled.csv`, `data/medhallu_pqa_artificial.csv` | The two original splits (1k and 9k). |
| `reference/` | The paper's reported tables as CSV, list of paper/code discrepancies, PubMedQA source file. |
| `code/medhallu_repro/` | Python package. Top-level: `detect.py` (detection, both protocols), `generate.py` (benchmark generation pipeline), `parsing.py` (released vs. corrected scorer), `metrics.py`, `entailment.py`, `backends.py` (vLLM / Hugging Face / OpenAI / mock), `data.py`, `prompts.py`. Subpackages: `stylecf/`, `rice/`, `evicon/`. |
| `code/scripts/` | Shell runners, table and figure builders, analysis scripts. |
| `code/tests/` | 33 offline tests with a mock model. |
| `code/configs/` | Paper model list and the paper's Table 2 values. |
| `notebooks/` | Colab notebooks used for all GPU runs. |
| `results/gpu_pqa_labeled/` | Per-judgement outputs of the 12 open models on the 1k split: `paper_protocol/` (one random answer per question, text verdicts) and `both_logprobs/` (both answers, label probabilities), plus `metrics.csv` and EviCon results `evicon_*.json`. |
| `results/cpu_small/` | CPU runs of Qwen2.5-0.5B/1.5B/3B on the 1k split. |
| `results/stylecf/` | Shortcut classifier results on 10k, including cross-fitted per-answer scores. |
| `results/final_10k/` | Summary of the final 10k GPU run (`KEY_RESULTS.md`, `summary.json`). |
| `results/analysis/` | Difficulty and category breakdowns used in Section "Detailed Analysis". |
| `results/FINDINGS.md`, `results/CPU_RESULTS.md` | Lab notebook of findings in the order we found them. |
| `docs/` | Next steps, human-audit guide, how to rerun the final stage, matched CPU/GPU check. |

Generated data that is **not** in the archive because of size: the two MedHallu-SC files
(`medhallu_neutral__Qwen2.5-32B-Instruct-AWQ.csv`, `medhallu_swapped__Qwen2.5-32B-Instruct-AWQ.csv`,
about 13 MB each) and the 10k per-judgement outputs (about 180 MB). Both are regenerated by
Steps 2 and 3 of `notebooks/MedHallu_SC_10k.ipynb` (Section 5 below). If you have them, put the two
SC files in `data/` and the per-judgement outputs in `results/results_10k/`.

---

## 3. Setup

Tested with Python 3.10 to 3.13 on Linux and in Google Colab.

```bash
git clone https://github.com/sundaramyadav/Medhallu-SC.git MedHallu-SC && cd MedHallu-SC
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r code/requirements.txt
# GPU machine only:
pip install vllm
```

Gated models (Llama, Gemma) need a Hugging Face token with access approved on the model pages:
`huggingface-cli login` (or set `HF_TOKEN`). The GPT-4o rows need `OPENAI_API_KEY`; without it
those rows are skipped (we did not run them).

All commands below are run from the archive root unless they start with `cd`.

---

## 4. Level 1: offline check (no GPU, no downloads, about 1 minute)

```bash
cd code
python -m pytest -q tests
```
Expected: `33 passed`. The tests run detection, parsing, metrics, the rewrite gate, RICE, RICE+,
the fine-tuning safeguards and the table builder end to end with a deterministic mock model.

## 5. Level 2: regenerate the tables and figures from the shipped results (CPU, minutes)

```bash
# Reproduction and "not sure" tables on the 1k split (writes LaTeX into results/tables/)
cd code
python scripts/make_gpu_tables.py --results ../results/gpu_pqa_labeled --paper ../results
cd ..
# Difficulty and category analysis + the difficulty figure
python code/scripts/analysis_shortcut_breakdown.py
python code/scripts/analysis_difficulty_1k.py
python code/scripts/make_difficulty_fig.py
# Matched CPU vs GPU sanity check for Qwen2.5-3B
python docs/ga_point3/matched_cpu_gpu.py
```

Re-score saved outputs with the released and the corrected parser:
```bash
cd code && python scripts/rescore.py ../results/gpu_pqa_labeled/paper_protocol ../results/gpu_pqa_labeled/both_logprobs
```

## 6. Level 3: CPU reproduction with small models (no GPU, several hours)

Runs Qwen2.5-0.5B/1.5B/3B on the 1k expert split (binary and not-sure prompts, with and without
knowledge, both protocols) and EviCon on top:
```bash
cd code
bash scripts/run_cpu_small.sh            # writes ../results/cpu_small/
python scripts/make_tables.py            # CPU tables
```
Individual steps, if you want to run one model:
```bash
python -m medhallu_repro.detect --backend hf-prefix --model Qwen/Qwen2.5-3B-Instruct \
    --split pqa_labeled --data-path ../data/medhallu_pqa_labeled.csv \
    --knowledge both --mode binary notsure --protocol both --logprobs --max-tokens 16 --out ../results/cpu_small
python -m medhallu_repro.evicon.run \
    --nok ../results/cpu_small/Qwen2.5-3B-Instruct__binary__noK__both__s0.jsonl \
    --k   ../results/cpu_small/Qwen2.5-3B-Instruct__binary__K__both__s0.jsonl \
    --notsure-k ../results/cpu_small/Qwen2.5-3B-Instruct__notsure__K__both__s0.jsonl \
    --split pqa_labeled --out ../results/cpu_small/evicon_Qwen2.5-3B-Instruct.json
```
Runs are resumable (`*.partial.jsonl`), and finished conditions are skipped.

## 7. Level 4: full GPU pipeline (what produced our results, about 30 A100-hours)

### 7a. 1k split, 12 models, both protocols (a few A100-hours)
```bash
cd code
SPLIT=pqa_labeled bash scripts/run_paper_gpu.sh       # outputs in ../results/paper_pqa_labeled/
python scripts/make_gpu_tables.py --results ../results/paper_pqa_labeled --paper ../results
```
`run_paper_gpu.sh` reads the model list from `configs/paper_models.txt`. For the full 10k
paper-protocol reproduction use `SPLIT=all`.

### 7b. MedHallu-SC, all methods, 10k (Colab, A100 40 GB or 80 GB)

1. Upload the `code/` folder and `data/medhallu_all_10k.csv` to `MyDrive/medhallu_Final/`.
2. In Colab, add the secrets `HF_TOKEN` (and optionally `OPENAI_API_KEY`).
3. Open `notebooks/MedHallu_SC_10k.ipynb`, set the runtime to A100, and run all cells. Every step
   writes to Drive and skips finished work, so after a disconnect just run all cells again.

| Step | What it does | Time (A100 40 GB) | Report section |
|---|---|---|---|
| 1 | Shortcut audit of the original 10k (TF-IDF, lexicon, length; grouped 5-fold cross-fitting) | < 1 min | Audit |
| 2 | Rewrite both answers into neutral and swapped registers with Qwen2.5-32B-Instruct-AWQ (3 candidates each, T=0.7) | 2 to 3 h | MedHallu-SC |
| 2c | Meaning-preservation gate v2 (destyle, DeBERTa-large-MNLI, number and negation checks) | 15 to 30 min | MedHallu-SC |
| 3 | Direct prompting (paper's method) with 12 models on original, neutral, swapped, with/without knowledge, label probabilities | 12 to 14 h | Results A |
| 4 | RICE (M2) with Qwen2.5-14B, Gemma-2-9B, Llama-3.1-8B, plus ablations | about 8 h | Results B |
| 5 | EviCon (M5) on every model and variant | about 1 h | Results D |
| 6 | Fine-tuned DeBERTa-v3-large, superseded by F2 below | | |
| 7 | Paper-protocol reproduction of Table 2 on 10k (sampled text, not-sure prompt) | about 8 h | Reproduction |
| 8 | Audits (style reliance, IRT) and a zip of results | minutes | Audit |

4. Then open `notebooks/MedHallu_SC_final.ipynb` and run all cells:

| Step | What it does | Time |
|---|---|---|
| F1 | Normalised direct prompting (M1) for the three judges | about 30 min |
| F2 | Fine-tuning (M4): DeBERTa-v3-large on original, original+neutral, original+neutral+swapped; 3 seeds; with and without knowledge. Casts to float32 and retries with half the learning rate if dev AUROC < 0.6 | 5 to 6 h |
| F3 | GPT-4o / GPT-4o-mini rows (only with an API key) | |
| F4 | RICE+ (M3), all paper tables with paired bootstrap CIs | a few minutes, CPU |
| F5 | Blinded human-audit sheet of 100 pairs | seconds |

F4 calls the table builder, which you can also run locally once the results are downloaded:
```bash
cd code
python -m medhallu_repro.stylecf.final_tables --res ../results/results_10k \
    --data ../data/medhallu_all_10k.csv \
    --csv neutral=../data/medhallu_neutral__Qwen2.5-32B-Instruct-AWQ.csv \
    --csv swapped=../data/medhallu_swapped__Qwen2.5-32B-Instruct-AWQ.csv \
    --out ../results/results_10k/tables
```
It writes T1 (reproduction vs. paper), T2 (shortcut), T3 (robustness, all models), T4 (RICE family
incl. RICE+), T5 (fine-tuning), T6 (style reliance) and T7 (gate acceptance) as CSV and LaTeX.

### 7c. Regenerating the benchmark itself (optional)

`code/medhallu_repro/generate.py` re-implements the paper's generation pipeline (generator,
three discriminators, NLI correctness check, TextGrad refinement, fallback) on the 1k PubMedQA
expert split. It needs a GPU with vLLM, `pip install openai textgrad`, and `OPENAI_API_KEY` for
the GPT-4o-mini discriminator. Run `bash code/scripts/run_generation.sh`. We used it only to check
the pipeline; all experiments use the released MedHallu data in `data/`.

---

## 8. Settings that matter for matching our numbers

- Detection: temperature 0.3, top-p 0.95, max 512 new tokens (paper protocol); label probabilities
  are read from the first generated token, P("1") / (P("0") + P("1")).
- Balanced protocol: both answers of every question are judged (2 x N judgements).
- Paired evaluation on MedHallu-SC: only the 4,279 questions accepted in both variants.
- Bootstrap: 1,000 resamples of questions, same resamples for all methods (paired).
- Fusions (RICE+, EviCon): logistic regression, standardised features, C=1, 5-fold GroupKFold by question.
- Fine-tuning: lr 1e-5, linear decay, 6% warm-up, weight decay 0.01, 2 epochs, effective batch 16,
  gradient clipping 1.0, seeds 0/1/2, float32 weights. Train on question index >= 2000, test on
  index < 2000 accepted in both variants (825 questions).
- Conformal abstention: alpha = 0.10, delta = 0.1, coverage grid in steps of 5%, half of the questions
  for calibration.
