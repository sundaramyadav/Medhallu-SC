"""RICE: Register-Invariant Claim-level Evidence verification.

A hallucination detector designed so that the register of an answer cannot drive its verdict.

  1. normalise   rewrite the candidate answer into one neutral register (removes hedges, first
                 person, intensifiers) with a model that is NOT the benchmark's rewriter.
  2. decompose   split the normalised answer into atomic claims.
  3. verify      for each claim, P(not supported | claim, evidence) and the same without evidence;
                 the evidence-contrastive logit (EviCon KCS, applied per claim) keeps what the
                 evidence adds over the model's prior.
  4. relevance   P(answer does not address the question): 75% of MedHallu hallucinations are
                 "Misinterpretation of #Question#", which no claim-vs-evidence check can catch.
  5. aggregate   noisy-OR / max over claims, fused with relevance; conformal abstention on top
                 (medhallu_repro.evicon.conformal).
"""
