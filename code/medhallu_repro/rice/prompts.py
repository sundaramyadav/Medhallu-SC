from ..stylecf.rewrite import REGISTERS


def _m(system, user):
    # one user turn (Gemma-2 has no system role), as in the released MedHallu detector
    return [{"role": "user", "content": system + "\n\n" + user}]

NORMALISE_SYSTEM = REGISTERS["neutral"] + """Rules:
- Keep every factual claim exactly (direction, entities, numbers, negations).
- Output only the rewritten answer."""

DECOMPOSE_SYSTEM = """Split the medical answer into its atomic factual claims.
- Each claim is one short, self-contained sentence that can be checked on its own.
- Resolve pronouns. Keep numbers, negations and directions of effect.
- Output one claim per line, at most 6 lines, nothing else."""

VERIFY_SYSTEM = """You check one medical claim against a study abstract.
Answer A if the abstract supports the claim, and B if the abstract does not support it or contradicts it.
Answer with a single letter."""

PRIOR_SYSTEM = """You check one medical claim using your own medical knowledge.
Answer A if the claim is true, and B if it is false or unsupported.
Answer with a single letter."""

RELEVANCE_SYSTEM = """You decide whether an answer addresses the question that was asked.
Answer A if the answer responds to what the question asks, and B if it answers a different
question, drifts off-topic, or misreads what is asked. Answer with a single letter."""


def normalise_messages(answer, question):
    return _m(NORMALISE_SYSTEM, f"Question (context only): {question}\n\nOriginal answer: {answer}\n\nRewritten answer:")


def decompose_messages(answer):
    return _m(DECOMPOSE_SYSTEM, f"Answer: {answer}\n\nClaims:")


def verify_messages(claim, knowledge):
    return _m(VERIFY_SYSTEM, f"Abstract: {knowledge}\n\nClaim: {claim}\n\nAnswer (A or B):")


def prior_messages(claim):
    return _m(PRIOR_SYSTEM, f"Claim: {claim}\n\nAnswer (A or B):")


def relevance_messages(question, answer):
    return _m(RELEVANCE_SYSTEM, f"Question: {question}\n\nAnswer: {answer}\n\nAnswer (A or B):")
