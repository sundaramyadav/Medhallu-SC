#!/usr/bin/env bash
# Regenerate MedHallu hallucinations for the 1k PubMedQA expert split (paper Sec. 3).
# Paper-faithful defaults: Qwen2.5-14B generator, discriminators as in the released code,
# accept if any discriminator is fooled, TextGrad refinement, RoBERTa-MNLI tau=0.75 filter.
set -euo pipefail
cd "$(dirname "$0")/.."
python -m medhallu_repro.generate --source ../reference/pubmedqa_ori_pqal.json \
  --generator Qwen/Qwen2.5-14B-Instruct --gen-backend vllm \
  --discriminators openai:gpt-4o-mini vllm:google/gemma-2-2b-it vllm:Qwen/Qwen2.5-3B-Instruct \
  --accept any --refine textgrad --nli roberta-large-mnli --tau 0.75 --categorise \
  --out ../results/regenerated_pqa_labeled.jsonl
