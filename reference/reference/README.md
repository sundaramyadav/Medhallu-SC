# Reference numbers from Pandit et al. (2025), MedHallu (arXiv:2502.14302)

Transcribed from the paper's tables (via the arXiv PDF) for comparison with our reproduction.
- table2_main.csv: Table 2, 10k samples, binary detection with / without knowledge (F1 positive class = hallucinated).
- table4_notsure_nok.csv / table5_notsure_k.csv: "not sure" option (F1_NS, P_NS with abstention; F1_R, P_R without; response %).
- table9_1k_qwen14b_generated.csv: Appendix Table 9, 1k pqa_labeled.
- table3_clusters.csv: semantic similarity of fooled vs not-fooled clusters.

Inconsistencies found in the paper itself (useful for the reproduction section):
1. Quality-check rule: Sec. 3 says majority vote of Gemma2 / GPT-4o-mini / Qwen2.5; Sec. 4 says "fools at least one" of GPT-4o-mini, Gemma2-9B, Qwen2.5-7B. Released code uses gpt-4o-mini, gemma-2-2b-it, Qwen2.5-3B-Instruct and "at least one".
2. Entailment model: RoBERTa-large-MNLI (Sec. 3, released code) vs DeBERTa-large-MNLI (Sec. 4); threshold 0.75 in text vs 0.5 default in code.
3. Regeneration budget: up to 5 TextGrad iterations (Sec. 3) vs 5 attempts (Sec. 4) vs 4 regenerations (Fig. 2); code: 5 attempts x 3 TextGrad steps.
4. Generator temperature 0.3-0.7 in text vs 0.8 in code; source split in code is pqa_artificial[:9000] only.
5. Table 8 delta-F1 arithmetic errors (Llama-3.1-8B 0.310 vs 0.257; BioMistral 0.001 vs 0.034).
6. Table 9 Qwen2.5-3B row equals the Table 2 row except Easy F1 (0.875 vs 0.667).
7. Released scorer (detection_vllm_notsurecase.py) checks substrings ['1','not','non'] before ['not sure','2'], so "not sure"/"non-hallucinated"/any "not" maps to label 1 (hallucinated).
8. Released scorer draws GT vs hallucinated with unseeded random.randint, so every model sees a different evaluation set.
9. Fallback selects the candidate MOST similar to GT (max cosine) though the column is named least_similar_answer.
