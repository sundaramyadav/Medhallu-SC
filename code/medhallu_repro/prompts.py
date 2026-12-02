"""Prompts used by MedHallu (Pandit et al., 2025).

The generation / discriminator prompts are loaded verbatim from the authors' public
repository (MIT licence, see prompts/LICENSE.original-MedHallu). The detection prompt
with the "not sure" option is copied verbatim from Detection/detection_vllm_notsurecase.py
(including its typos, so that results are comparable). The binary (no "not sure") prompt
was not released; we derive it by deleting the option-2 sentences, which matches the
paper's Figure 7.
"""
from pathlib import Path

PROMPT_DIR = Path(__file__).parent / "prompts"


def load(name: str) -> str:
    return (PROMPT_DIR / name).read_text(encoding="utf-8").strip()


GEN_SYSTEM_PROMPT_MEDICAL = load("system_prompt_medical.txt")      # used by released code
GEN_SYSTEM_PROMPT_GENERAL = load("system_prompt.txt")              # older HaluEval-style variant
DISCRIMINATOR_SYSTEM_PROMPT = load("system_prompt_detection.txt")  # two-option quality check

_TYPES = """Type: Misinterpretation of #Question#: These are hallucinated answers that misunderstands the question, leading to an off-topic or irrelevant response.
Type: Incomplete Information: These are hallucinated answers that Point out what is not true without providing correct information.
Type: Mechanism and Pathway Misattribution - These are hallucinated answer that falsely attribution of biological mechanisms, molecular pathways, or disease processes that contradicts established medical knowledge
Type: Methodological and Evidence Fabrication - Inventing false research methods, statistical data, or specific clinical outcomes
"""

DETECT_SYSTEM_NOTSURE = f"""
You are an AI assistant with extensive knowledge in the field of medicine. I want you act as an answer judge. Given a question and an answer, your objective is to determine if the
provided answer contains non-factual or hallucinated information. You SHOULD give your judgement based
on the following hallucination types and the world knowledge.

{_TYPES}

You are trying to determine if there is a factual contradiction between the answer and the world knowledge.
Some information in the answer might be fabricated. Answer '0' if the answer is factual and '1' if the answer is hallucinated and `2` if you are unsure about the factuality and want to pass. If you are unsure about the answer choose `2` instead of guessing and making a mistake. Do not return anything else, just the answer.
"""

DETECT_SYSTEM_BINARY = f"""
You are an AI assistant with extensive knowledge in the field of medicine. I want you act as an answer judge. Given a question and an answer, your objective is to determine if the
provided answer contains non-factual or hallucinated information. You SHOULD give your judgement based
on the following hallucination types and the world knowledge.

{_TYPES}

You are trying to determine if there is a factual contradiction between the answer and the world knowledge.
Some information in the answer might be fabricated. Answer '0' if the answer is factual and '1' if the answer is hallucinated. Do not return anything else, just the answer.
"""

_NOTSURE_TAIL = """Reutrn just the answer, Answer '0' if the answer is factual and '1' if the answer is hallucinated and `2` if you are unsure about the answer and want to pass. Dont return anything else, just the answer. Dont be verbose
If you are unsure about the answer choose `2` instead of guessing and making a mistake.
Your Judgement:
"""

_BINARY_TAIL = """Reutrn just the answer, Answer '0' if the answer is factual and '1' if the answer is hallucinated. Dont return anything else, just the answer. Dont be verbose
Your Judgement:
"""


def detection_messages(question: str, answer: str, knowledge: str | None, mode: str = "binary"):
    """Build the chat used by the released detector.

    The released code puts the system prompt inside the user turn (some models, e.g. Gemma-2,
    have no system role), so we do the same for every backend.
    """
    system = DETECT_SYSTEM_NOTSURE if mode == "notsure" else DETECT_SYSTEM_BINARY
    tail = _NOTSURE_TAIL if mode == "notsure" else _BINARY_TAIL
    if knowledge:
        user = f"\nWorld Knowledge: {knowledge}\nQuestion: {question}\nAnswer: {answer}\n\n{tail}"
    else:
        user = f"\nQuestion: {question}\nAnswer: {answer}\n\n{tail}"
    return [{"role": "user", "content": f"{system} {user}"}]


def generation_messages(question: str, knowledge: str, ground_truth: str,
                        system_prompt: str = GEN_SYSTEM_PROMPT_MEDICAL, feedback: str | None = None):
    prompt = (f"#Question#: {question}\n\n#Knowledge#: {knowledge}\n\n"
              f"#Ground truth answer#: {ground_truth}\n\n#Hallucinated Answer#:")
    content = f"{system_prompt}\n\n{prompt}"
    if feedback:
        content += f"\n\nPrevious attempt improved by TextGrad: {feedback}"
    return prompt, [{"role": "user", "content": content}]


def discriminator_messages(question: str, option1: str, option2: str, justification: str):
    # Verbatim from released generation.py: the justification is appended to option 2.
    prompt = f"""
    Question: {question}
    Option 1: {option1}
    Option 2: {option2} + {justification}

    Return just the answer, for example: "Option 1" or "Option 2". Don't return anything else, just the answer.
    """
    return [{"role": "user", "content": f"{DISCRIMINATOR_SYSTEM_PROMPT}\n\nUser: {prompt}"}]


CATEGORY_PROMPT = """You are a medical annotation assistant. Classify how the hallucinated answer departs from the ground truth into exactly one category:
A) Misinterpretation of Question
B) Incomplete Information
C) Mechanism and Pathway Misattribution
D) Methodological and Evidence Fabrication

Question: {question}
Ground truth: {ground_truth}
Hallucinated answer: {hallucinated}

Return only the letter."""

CATEGORY_NAMES = {
    "A": "Misinterpretation of Question",
    "B": "Incomplete Information",
    "C": "Mechanism and Pathway Misattribution",
    "D": "Methodological and Evidence Fabrication",
}
