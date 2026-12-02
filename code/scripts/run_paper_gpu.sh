#!/usr/bin/env bash
# Full reproduction of Tables 2/4/5 on a GPU machine (one A100-80GB or 2x24GB with --tp 2).
# Needs: pip install -r requirements.txt vllm openai; huggingface-cli login (gated Llama/Gemma);
# export OPENAI_API_KEY=... for the GPT rows.
set -euo pipefail
cd "$(dirname "$0")/.."
SPLIT=${SPLIT:-all}            # all = 10k (Table 2); pqa_labeled = 1k (Tables 8/9)
OUT=${OUT:-../results/paper_${SPLIT}}
SEEDS=${SEEDS:-"0 1 2"}
grep -v '^#' configs/paper_models.txt | while read -r BACKEND MODEL; do
  [ -z "$BACKEND" ] && continue
  EXTRA=""; [ "$BACKEND" = openai ] && EXTRA="--max-tokens 4"
  # Paper protocol: random GT/hallucinated per question, sampled text (T=0.3), binary + not-sure.
  python -m medhallu_repro.detect --backend "$BACKEND" --model "$MODEL" --split "$SPLIT" \
      --knowledge both --mode binary notsure --protocol random --seeds $SEEDS $EXTRA --out "$OUT/paper_protocol"
  # Balanced protocol with label probabilities, used by EviCon.
  python -m medhallu_repro.detect --backend "$BACKEND" --model "$MODEL" --split "$SPLIT" \
      --knowledge both --mode binary notsure --protocol both --logprobs $EXTRA --out "$OUT/both_logprobs"
done
