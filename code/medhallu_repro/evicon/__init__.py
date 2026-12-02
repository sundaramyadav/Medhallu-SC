"""EviCon: Evidence-Contrastive scoring with Conformal abstention for medical hallucination detection.

Components
  PV   probabilistic verdict  p = P('1') / (P('0') + P('1')) read from the first output token.
  KCS  knowledge-contrastive score  s_beta = (1+beta) * logit p_K - beta * logit p_0, which rewards
       the part of the verdict that the evidence adds on top of the model's parametric prior.
  EGF  evidence-grounding features from an NLI cross-encoder (answer vs. each knowledge sentence)
       and question-answer relevance, fused with PV/KCS by a small logistic model.
  CA   conformal abstention (Learn-then-Test) that replaces the prompted "not sure" option with an
       abstention rule whose error among answered cases is bounded by alpha w.p. >= 1 - delta.
"""
