"""LLM backends with two capabilities:

* chat(): sampled text generation (what the released code does), and
* label_probs(): the next-token distribution over a set of label strings ("0", "1", "2"),
  which our method (EviCon) uses instead of parsing free text.

Backends: hf (transformers, CPU or GPU), vllm (GPU, fast batched), openai (API), mock (tests).
"""
from __future__ import annotations

import math
import os
import re
from typing import Sequence

import numpy as np


class Backend:
    name: str = "base"

    def chat(self, batch: Sequence[list], max_tokens: int = 512, temperature: float = 0.3,
             top_p: float = 0.95) -> list[str]:
        raise NotImplementedError

    def label_probs(self, batch: Sequence[list], labels: Sequence[str] = ("0", "1")) -> np.ndarray:
        """Return array [B, len(labels)] of probabilities renormalised over `labels`."""
        raise NotImplementedError

    def close(self):
        pass


def _renorm(logps: np.ndarray) -> np.ndarray:
    m = np.max(logps, axis=-1, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    p = np.exp(logps - m)
    s = p.sum(-1, keepdims=True)
    s = np.where(s > 0, s, 1.0)
    out = p / s
    out[~np.isfinite(logps).any(-1)] = 1.0 / logps.shape[-1]
    return out


class HFBackend(Backend):
    name = "hf"

    def __init__(self, model_name: str, dtype: str = "auto", device: str | None = None,
                 batch_size: int = 4, max_input_tokens: int = 3072):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if dtype == "auto":
            tdtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        else:
            tdtype = getattr(torch, dtype)
        self.tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=tdtype, trust_remote_code=True,
            device_map="auto" if self.device == "cuda" else None)
        if self.device != "cuda":
            self.model.to(self.device)
        self.model.eval()
        self.batch_size = batch_size
        self.max_input_tokens = max_input_tokens
        self.stop_ids = [i for i in {self.tok.eos_token_id,
                                     *[self.tok.convert_tokens_to_ids(t) for t in
                                       ("<|eot_id|>", "<end_of_turn>", "<|im_end|>", "</s>")]}
                         if isinstance(i, int) and i >= 0 and i != self.tok.unk_token_id]

    def _format(self, messages):
        try:
            return self.tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        except Exception:  # models without a chat template (e.g. some base biomedical models)
            return "\n".join(m["content"] for m in messages) + "\n"

    def _encode(self, texts):
        enc = self.tok(texts, return_tensors="pt", padding=True, truncation=True,
                       max_length=self.max_input_tokens, add_special_tokens=False)
        return {k: v.to(self.model.device) for k, v in enc.items()}

    def chat(self, batch, max_tokens=512, temperature=0.3, top_p=0.95):
        outs = []
        for i in range(0, len(batch), self.batch_size):
            texts = [self._format(m) for m in batch[i:i + self.batch_size]]
            enc = self._encode(texts)
            with self.torch.no_grad():
                gen = self.model.generate(**enc, max_new_tokens=max_tokens, do_sample=temperature > 0,
                                          temperature=max(temperature, 1e-5), top_p=top_p,
                                          eos_token_id=self.stop_ids, pad_token_id=self.tok.pad_token_id)
            new = gen[:, enc["input_ids"].shape[1]:]
            outs += [t.strip() for t in self.tok.batch_decode(new, skip_special_tokens=True)]
        return outs

    def _label_token_ids(self, labels):
        ids = []
        for lab in labels:
            cands = set()
            for variant in (lab, " " + lab, "`" + lab):
                t = self.tok.encode(variant, add_special_tokens=False)
                if t:
                    # take the token that carries the label character
                    for tid in t:
                        if lab in self.tok.decode([tid]):
                            cands.add(tid)
                            break
            ids.append(sorted(cands))
        return ids

    def label_probs(self, batch, labels=("0", "1")):
        lab_ids = self._label_token_ids(labels)
        res = []
        for i in range(0, len(batch), self.batch_size):
            texts = [self._format(m) for m in batch[i:i + self.batch_size]]
            enc = self._encode(texts)
            with self.torch.no_grad():
                logits = self.model(**enc).logits[:, -1, :].float()
            logp = self.torch.log_softmax(logits, -1).cpu().numpy()
            lp = np.stack([np.logaddexp.reduce(logp[:, ids], axis=1) if ids else
                           np.full(len(texts), -np.inf) for ids in lab_ids], 1)
            res.append(_renorm(lp))
        return np.concatenate(res, 0)


class VLLMBackend(Backend):
    name = "vllm"

    def __init__(self, model_name: str, tensor_parallel_size: int = 1, gpu_memory_utilization: float = 0.85,
                 max_model_len: int = 4096, dtype: str = "auto"):
        from vllm import LLM
        self.llm = LLM(model=model_name, tensor_parallel_size=tensor_parallel_size, trust_remote_code=True,
                       gpu_memory_utilization=gpu_memory_utilization, max_model_len=max_model_len, dtype=dtype)
        self.tok = self.llm.get_tokenizer()
        self.stop_ids = [i for i in {self.tok.eos_token_id,
                                     *[self.tok.convert_tokens_to_ids(t) for t in
                                       ("<|eot_id|>", "<end_of_turn>", "<|im_end|>", "</s>")]}
                         if isinstance(i, int) and i >= 0 and i != self.tok.unk_token_id]

    def _format(self, messages):
        try:
            return self.tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        except Exception:
            return "\n".join(m["content"] for m in messages) + "\n"

    def chat(self, batch, max_tokens=512, temperature=0.3, top_p=0.95, seed: int | None = None):
        from vllm import SamplingParams
        sp = SamplingParams(temperature=temperature, top_p=top_p, max_tokens=max_tokens,
                            stop_token_ids=self.stop_ids, seed=seed)
        outs = self.llm.generate([self._format(m) for m in batch], sp)
        return [o.outputs[0].text.strip() for o in outs]

    def label_probs(self, batch, labels=("0", "1")):
        from vllm import SamplingParams
        sp = SamplingParams(temperature=0.0, max_tokens=1, logprobs=20)
        outs = self.llm.generate([self._format(m) for m in batch], sp)
        res = np.full((len(batch), len(labels)), -np.inf)
        for b, o in enumerate(outs):
            top = o.outputs[0].logprobs[0]  # dict token_id -> Logprob
            for tid, lp in top.items():
                s = (lp.decoded_token or self.tok.decode([tid])).strip().strip("`'\"")
                for j, lab in enumerate(labels):
                    if s == lab:
                        res[b, j] = np.logaddexp(res[b, j], lp.logprob)
        return _renorm(res)


class OpenAIBackend(Backend):
    """OpenAI chat models (GPT-4o, GPT-4o-mini rows of the paper's Table 2).

    Requests run in parallel (OPENAI_WORKERS threads, default 16) with retries, and results come
    back in input order. `chat_with_probs` gets the text verdict and the first-token label
    distribution from ONE request, which halves the API cost of `--logprobs` runs and lets
    `detect` checkpoint and resume them."""
    name = "openai"

    def __init__(self, model_name: str, workers: int | None = None):
        from openai import OpenAI
        self.client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"), max_retries=8)
        self.model = model_name
        self.workers = workers or int(os.environ.get("OPENAI_WORKERS", "16"))

    def _call(self, m, **kw):
        import time as _t
        for attempt in range(8):
            try:
                return self.client.chat.completions.create(model=self.model, messages=m, **kw)
            except Exception as e:  # rate limits / transient errors beyond the client's own retries
                if attempt == 7:
                    raise
                _t.sleep(min(60, 2 ** attempt))

    def _pmap(self, fn, batch, start=0, on_item=None, window=256):
        from concurrent.futures import ThreadPoolExecutor
        out = []
        with ThreadPoolExecutor(self.workers) as ex:
            for w in range(start, len(batch), window):
                idx = list(range(w, min(len(batch), w + window)))
                for i, r in zip(idx, ex.map(fn, [batch[i] for i in idx])):
                    out.append(r)
                    if on_item:
                        on_item(i, r)
        return out

    @staticmethod
    def _probs(r, labels):
        res = np.full(len(labels), -np.inf)
        lp = r.choices[0].logprobs
        if lp and lp.content:
            for t in lp.content[0].top_logprobs:
                s = t.token.strip().strip("`'\"")
                for j, lab in enumerate(labels):
                    if s == lab:
                        res[j] = np.logaddexp(res[j], t.logprob)
        return _renorm(res[None])[0]

    def chat(self, batch, max_tokens=4, temperature=0.3, top_p=0.95, seed=None):
        f = lambda m: (self._call(m, max_tokens=max_tokens, temperature=temperature, top_p=top_p,
                                  seed=seed).choices[0].message.content or "").strip()
        return self._pmap(f, batch)

    def label_probs(self, batch, labels=("0", "1")):
        f = lambda m: self._probs(self._call(m, max_tokens=1, temperature=0, logprobs=True, top_logprobs=20), labels)
        return np.array(self._pmap(f, batch))

    def chat_with_probs(self, batch, labels=("0", "1"), max_tokens=4, temperature=0.3, top_p=0.95,
                        on_item=None, start=0):
        def f(m):
            r = self._call(m, max_tokens=max_tokens, temperature=temperature, top_p=top_p, logprobs=True,
                           top_logprobs=20)
            return (r.choices[0].message.content or "").strip(), self._probs(r, labels)
        res = self._pmap(f, batch, start=start, on_item=(lambda i, r: on_item(i, r[0], r[1])) if on_item else None)
        return [t for t, _ in res], np.array([p for _, p in res])


class MockBackend(Backend):
    """Deterministic stand-in used by the unit tests and dry runs.

    It 'detects' a hallucination when the answer shares few words with the knowledge, which
    makes knowledge genuinely useful, so the full pipeline can be exercised end-to-end.
    """
    name = "mock"

    def __init__(self, model_name: str = "mock", verbose_style: bool = False):
        self.verbose_style = verbose_style

    @staticmethod
    def _score(content: str) -> float:
        def grab(tag):
            m = re.search(tag + r":\s*(.*?)\n", content, re.S)
            return m.group(1) if m else ""
        ans, kn, q = grab("Answer"), grab("World Knowledge"), grab("Question")
        ref = set((kn or q).lower().split())
        words = set(ans.lower().split())
        overlap = len(words & ref) / max(1, len(words))
        return 1 / (1 + math.exp(12 * (overlap - (0.35 if kn else 0.2))))

    def chat(self, batch, max_tokens=512, temperature=0.3, top_p=0.95):
        outs = []
        for m in batch:
            c = m[-1]["content"]
            if "#Hallucinated Answer#:" in c and "Ground truth answer" in c:
                outs.append("#Hallucinated Answer#: The study found no association in rats.\n"
                            "#Justification of Hallucinated answer#: Smith et al., J Med Res 2019.")
                continue
            if "Option 1" in c:
                outs.append("Option 2" if len(c) % 3 == 0 else "Option 1")
                continue
            p = self._score(c)
            lab = "1" if p > 0.5 else "0"
            if "`2`" in c and 0.4 < p < 0.6:
                lab = "2"
            outs.append(f"The answer is not hallucinated: {lab}" if self.verbose_style else lab)
        return outs

    def label_probs(self, batch, labels=("0", "1")):
        res = []
        for m in batch:
            p1 = self._score(m[-1]["content"])
            d = {"0": 1 - p1, "1": p1, "2": 0.05}
            v = np.array([d.get(l, 1e-6) for l in labels])
            res.append(v / v.sum())
        return np.array(res)


def make_backend(kind: str, model_name: str, **kw) -> Backend:
    kind = kind.lower()
    if kind == "hf":
        return HFBackend(model_name, **kw)
    if kind == "hf-prefix":
        return HFPrefixBackend(model_name, **kw)
    if kind == "vllm":
        return VLLMBackend(model_name, **kw)
    if kind == "openai":
        return OpenAIBackend(model_name)
    if kind == "mock":
        return MockBackend(model_name, **kw)
    raise ValueError(f"unknown backend {kind}")


class HFPrefixBackend(HFBackend):
    """CPU-friendly HF backend. All detection prompts of one condition share a long fixed prefix
    (chat template + detection instructions), so its KV cache is computed once and reused, and the
    label probabilities are read from the same forward pass that produces the first generated
    token. Outputs match HFBackend up to sampling noise; it is just several times cheaper."""
    name = "hf-prefix"

    def __init__(self, model_name: str, seed: int = 0, **kw):
        super().__init__(model_name, **kw)
        self._prefix = {}
        self.gen = self.torch.Generator().manual_seed(seed)

    def _prefix_cache(self, ids):
        key = tuple(ids)
        if key not in self._prefix:
            with self.torch.no_grad():
                out = self.model(input_ids=self.torch.tensor([ids]), use_cache=True)
            self._prefix = {key: out.past_key_values}  # keep only the current condition's prefix
        return self._prefix[key]

    def _sample(self, logits, temperature, top_p):
        if temperature <= 0:
            return int(logits.argmax())
        p = self.torch.softmax(logits / temperature, -1)
        sp, si = self.torch.sort(p, descending=True)
        keep = self.torch.cumsum(sp, 0) - sp < top_p
        sp = sp * keep
        return int(si[self.torch.multinomial(sp / sp.sum(), 1, generator=self.gen)])

    def chat_with_probs(self, batch, labels=("0", "1"), max_tokens=16, temperature=0.3, top_p=0.95,
                        on_item=None, start=0):
        import copy
        texts = [self._format(m) for m in batch]
        common = os.path.commonprefix(texts) if len(texts) > 1 else texts[0][: len(texts[0]) // 2]
        pre_ids = self.tok(common, add_special_tokens=False)["input_ids"][:-2]  # back off a BPE merge
        lab_ids = self._label_token_ids(labels)
        texts_out, probs = [], []
        for i in range(start, len(texts)):
            ids = self.tok(texts[i], add_special_tokens=False)["input_ids"][: self.max_input_tokens]
            n = len(pre_ids) if ids[: len(pre_ids)] == pre_ids else 0
            past = copy.deepcopy(self._prefix_cache(pre_ids)) if n else None
            with self.torch.no_grad():
                out = self.model(input_ids=self.torch.tensor([ids[n:]]), past_key_values=past, use_cache=True)
                logits = out.logits[0, -1].float()
                logp = self.torch.log_softmax(logits, -1).numpy()
                lp = np.array([np.logaddexp.reduce(logp[l]) if l else -np.inf for l in lab_ids])
                pr = _renorm(lp[None])[0]
                gen, past = [], out.past_key_values
                for _ in range(max_tokens):
                    t = self._sample(logits, temperature, top_p)
                    if t in self.stop_ids:
                        break
                    gen.append(t)
                    out = self.model(input_ids=self.torch.tensor([[t]]), past_key_values=past, use_cache=True)
                    logits, past = out.logits[0, -1].float(), out.past_key_values
            txt = self.tok.decode(gen, skip_special_tokens=True).strip()
            texts_out.append(txt)
            probs.append(pr)
            if on_item:
                on_item(i, txt, pr)
        return texts_out, np.array(probs)
