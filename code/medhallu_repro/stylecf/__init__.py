"""StyleCF: style-controlled counterfactual audit and benchmark for MedHallu.

Finding that motivates it: in MedHallu every ground-truth answer is the human-written conclusion of a
PubMed abstract and every hallucinated answer is written by an LLM. An answer-only bag-of-words
classifier (no question, no knowledge, no LLM) separates them with AUROC about 0.98, on hard items
too. So the benchmark rewards detecting register (hedging, first person, "our results suggest")
rather than checking the answer against the evidence.

Modules
  shortcut   answer-only shortcut detectors (TF-IDF + hedging lexicon) and per-item style scores.
  irt        model-independent item difficulty from a models x items response matrix (2PL IRT).
  rewrite    prompts and runner that rewrite BOTH answers of a pair into one controlled register
             (neutral) or into the opposite register (swapped), giving style-controlled datasets in
             the MedHallu csv format, so `medhallu_repro.detect --data-path` runs on them unchanged.
  verify     acceptance gates for rewrites: meaning preserved (bidirectional NLI), numbers and
             negations preserved, length matched, shortcut neutralised.
  audit      CLI that measures how much existing detector runs rely on style.
"""
