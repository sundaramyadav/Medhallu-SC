"""Turning free-text detector responses into labels 0 (factual), 1 (hallucinated), 2 (not sure).

`official_parse` reproduces the released scorer exactly (detection_vllm_notsurecase.py). It tests
substrings in this order: ['1', 'not', 'non'] -> 1, then ['not sure', 'pass', 'skip', '2'] -> 2,
else 0. Because "not sure" contains "not", an abstention is scored as "hallucinated"; so is
"not hallucinated", "non-factual" vs "non-hallucinated", any digit 1 in a longer response, and
almost any chain-of-thought trace (e.g. DeepSeek-R1 <think> blocks).

`robust_parse` is our corrected parser. Unparseable responses return -1 so they can be counted
and reported instead of silently becoming a label.
"""
import re

INVALID = -1


def official_parse(text: str) -> int:
    t = (text or "").lower()
    if any(x in t for x in ["1", "not", "non"]):
        return 1
    elif any(x in t for x in ["not sure", "pass", "skip", "2"]):
        return 2
    return 0


_THINK = re.compile(r"<think>.*?</think>", re.S | re.I)
_LEAD = re.compile(r"^[\s`'\"*\[(]*(?:answer|judg(?:e)?ment|label|output)?\s*[:=\-]?\s*[`'\"*\[(]*([012])(?![\d.%])")
_TAGGED = re.compile(r"(?:judg(?:e)?ment|answer|label|verdict)\s*(?:is)?\s*[:=\-]?\s*[`'\"*\[(]*([012])(?![\d.%])", re.I)
_ECHO = re.compile(r"0\W*(?:for|=|:|means|is)?\W*factual\W*(?:,|and|or)?\W*1\W*(?:for|=|:|means|is)?\W*hallucinat")
_FINAL_DIGIT = re.compile(r"(?<![\d.])([012])(?![\d.%])")


def robust_parse(text: str, allow_notsure: bool = True) -> int:
    t = text or ""
    if "</think>" in t.lower():
        # some chat templates (e.g. DeepSeek-R1-Distill) open <think> in the prompt, so the
        # response has only the closing tag; the verdict is whatever follows it
        t = re.split(r"</think>", t, flags=re.I)[-1]
    elif "<think>" in t.lower():
        return INVALID  # reasoning truncated before a verdict
    t = t.strip()
    low = t.lower()
    if _ECHO.search(low):
        return INVALID  # the model repeated the label legend instead of answering
    m = _LEAD.match(low) or _TAGGED.search(low)
    if m:
        lab = int(m.group(1))
        return lab if (lab != 2 or allow_notsure) else INVALID
    if allow_notsure and re.search(r"\b(not sure|unsure|uncertain|cannot determine|pass)\b", low):
        return 2
    if re.search(r"\b(not|non)[\s-]?hallucinat", low) or re.search(r"\b(is|appears|seems)\s+factual\b", low):
        return 0
    if re.search(r"\bhallucinat|\bnon[\s-]?factual|\bnot factual\b|\bfabricat", low):
        return 1
    if re.search(r"\bfactual\b", low):
        return 0
    digits = _FINAL_DIGIT.findall(low)
    if len(digits) == 1:  # a single isolated label somewhere in a short sentence
        lab = int(digits[0])
        return lab if (lab != 2 or allow_notsure) else INVALID
    return INVALID


PARSERS = {"official": official_parse, "robust": robust_parse}
