#!/usr/bin/env bash
# CPU run queue used for the paper's small-model results (resumable; re-run after any interruption).
# Order: 0.5B (all conditions) -> 3B binary -> 3B not-sure -> 1.5B, each on the 1k split, both answers shown.
set -uo pipefail
cd "$(dirname "$0")/.."
OUT=${OUT:-../results/cpu_small}
mkdir -p "$OUT"
det() { python -m medhallu_repro.detect --backend hf-prefix --model "$1" --split pqa_labeled \
          --knowledge both --mode $2 --protocol both --logprobs --max-tokens 16 --out "$OUT"; }
ev() { T=$(basename "$1")
  python -m medhallu_repro.evicon.run --nok "$OUT/${T}__binary__noK__both__s0.jsonl" \
    --k "$OUT/${T}__binary__K__both__s0.jsonl" --notsure-k "$OUT/${T}__notsure__K__both__s0.jsonl" \
    --split pqa_labeled --feat-cache "$OUT/evidence_features.parquet" --out "$OUT/evicon_${T}.json"; }
det Qwen/Qwen2.5-0.5B-Instruct "binary notsure" && ev Qwen/Qwen2.5-0.5B-Instruct
det Qwen/Qwen2.5-3B-Instruct binary
det Qwen/Qwen2.5-3B-Instruct notsure && ev Qwen/Qwen2.5-3B-Instruct
det Qwen/Qwen2.5-1.5B-Instruct "binary notsure" && ev Qwen/Qwen2.5-1.5B-Instruct
echo QUEUE_DONE
