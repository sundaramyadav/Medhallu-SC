#!/usr/bin/env bash
# Small-scale reproduction that fits a CPU-only machine (<=3B models, 1k expert-labelled split).
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=${OUT:-../results/cpu_small}
N=${N:-1000}
for MODEL in Qwen/Qwen2.5-0.5B-Instruct Qwen/Qwen2.5-1.5B-Instruct Qwen/Qwen2.5-3B-Instruct; do
  python -m medhallu_repro.detect --backend hf --model "$MODEL" --split pqa_labeled --max-samples "$N" \
      --knowledge both --mode binary notsure --protocol both --logprobs --max-tokens 16 --batch-size 8 --out "$OUT"
  TAG=$(basename "$MODEL")
  python -m medhallu_repro.evicon.run --nok "$OUT/${TAG}__binary__noK__both__s0.jsonl" \
      --k "$OUT/${TAG}__binary__K__both__s0.jsonl" --notsure-k "$OUT/${TAG}__notsure__K__both__s0.jsonl" \
      --split pqa_labeled --out "$OUT/evicon_${TAG}.json"
done
