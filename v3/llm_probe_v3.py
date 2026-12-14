"""
Tier-2/3 signals from the answering LLM, through Ollama (no build step: one install command on Kaggle,
the same `ollama pull qwen3.5:9b` locally), so the learned network describes the deployed model.

    ClosedBookConfidence  P("I don't know") as the answer to the bare question
    GroundedConfidence    P("I don't know") as the answer to the RAG prompt (question + passages)
    ParametricAgreement   short closed-book answer vs the extractive span from the passages (tier 3)

P("I don't know") is computed by TEACHER FORCING: the probability of the exact text "I don't know", one
token at a time. Ollama returns the top-20 next tokens as TEXT (it has no tokenizer endpoint), so at each
step we take the listed token that continues the target text. That is exact while the true token is in
the top 20; otherwise the step gets the floor value (smallest listed log-prob) and the result is an
upper bound - flagged in `floored`.

Thinking is OFF (Qwen3.5 thinks by default): prompts are sent RAW, rendered with an empty think block,
exactly what the chat template produces with enable_thinking=False. The smoke test checks this.
"""

from __future__ import annotations

import json
import math
import re
import urllib.request
from dataclasses import dataclass
from typing import Optional

ANSWER_INSTRUCTION = (
    "Answer the question using the context passages if they help. "
    "Reply with the answer only, in a few words. "
    "If you do not know the answer, reply exactly: I don't know.\n\n"
    "Context:\n{context}\n\nQuestion: {question}"
)
CLOSED_BOOK_INSTRUCTION = (
    "Answer the question from your own knowledge. Reply with the answer only, in a few words. "
    "If you do not know the answer, reply exactly: I don't know.\n\nQuestion: {question}"
)
IDK = "I don't know"
# prompts for the actions (label_v3.py); every one renders through render_qwen with thinking off
REWRITE_INSTRUCTION = (
    "Rewrite the last question so that it can be understood on its own, without the conversation: replace "
    "pronouns and vague references with the names they refer to. If it already stands alone, repeat it "
    "unchanged. Reply with the question only.\n\nConversation so far:\n{turns}\n\nLast question: {question}"
)
QUERY_INSTRUCTION = (
    "Write a short Wikipedia search query (2 to 6 words, the key names and terms) that would find the page "
    "answering this question. Reply with the query only.\n\n{turns}Question: {question}"
)
DECOMPOSE_INSTRUCTION = (
    "Break the question into at most 3 simple questions that can each be answered with one fact, in the order "
    "they must be answered. Refer to the answer of an earlier one as #1, #2. One question per line, no numbering. "
    "If the question is already simple, write it unchanged on one line.\n\nQuestion: {question}"
)


def render_qwen(user: str, system: Optional[str] = None) -> str:
    """Qwen chat format with thinking disabled (empty think block), for Ollama's raw mode."""
    s = f"<|im_start|>system\n{system}<|im_end|>\n" if system else ""
    return s + f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def rag_prompt(question, passages, conversation=None, k=5):
    ctx = "\n".join(f"[{i + 1}] {p}" for i, p in enumerate(passages[:k])) or "(none)"
    user = ANSWER_INSTRUCTION.format(context=ctx, question=question)
    if conversation:
        turns = "\n".join(f"Q: {q}\nA: {a}" for q, a in conversation)
        user = user.replace("\n\nQuestion: ", f"\n\nConversation so far:\n{turns}\n\nQuestion: ", 1)
    return render_qwen(user)


def clean(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    return text.split("\n")[0].strip()


@dataclass
class Score:
    logprob: float          # sum over the continuation tokens
    tokens: int
    floored: int            # tokens not in the top-N list (logprob is then an upper bound)

    @property
    def prob(self):
        return math.exp(self.logprob)

    @property
    def mean(self):
        return self.logprob / max(self.tokens, 1)


MODEL = "qwen3.5:9b"
NUM_CTX = 8192        # must be the SAME on every request: Ollama reloads the model when num_ctx changes
TOP_N = 20            # Ollama's maximum top_logprobs
WORD_PIECE = re.compile(r"\s?\w+|\s?[^\w\s]|\s+")


class OllamaLLM:
    def __init__(self, url="http://127.0.0.1:11434", model=MODEL, timeout=600):
        self.url, self.model, self.timeout = url.rstrip("/"), model, timeout

    # ---- transport ----------------------------------------------------------------------
    def _post(self, path, payload):
        req = urllib.request.Request(self.url + path, data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read())

    def complete(self, prompt, n_predict=24, top_logprobs=0, stop=("<|im_end|>", "\n")):
        payload = {"model": self.model, "prompt": prompt, "raw": True, "stream": False, "keep_alive": -1,
                   "options": {"temperature": 0.0, "top_k": 1, "seed": 0, "num_predict": n_predict,
                               "num_ctx": NUM_CTX, "stop": list(stop)}}
        if top_logprobs:
            payload.update(logprobs=True, top_logprobs=top_logprobs)
        return self._post("/api/generate", payload)

    @staticmethod
    def timings(resp):
        """Ollama's counters (durations in ns) -> tokens per second."""
        tps = lambda n, ns: n / (ns / 1e9) if n and ns else None
        return {"prompt_per_second": tps(resp.get("prompt_eval_count"), resp.get("prompt_eval_duration")),
                "predicted_per_second": tps(resp.get("eval_count"), resp.get("eval_duration"))}

    @staticmethod
    def _top(resp):
        """Top next-token log-probs {token text: logprob} at the first generated position."""
        lp = resp.get("logprobs") or []
        if not lp:
            return {}
        out = {}
        for t in lp[0].get("top_logprobs") or [lp[0]]:
            out[t["token"]] = max(out.get(t["token"], -math.inf), t["logprob"])
        return out

    # ---- teacher forcing ----------------------------------------------------------------
    def score(self, prompt: str, continuation: str) -> Score:
        """log P(continuation | prompt), token by token (Ollama reuses the cached prompt prefix)."""
        total, floored, steps, rest = 0.0, 0, 0, continuation
        while rest:
            top = self._top(self.complete(prompt, n_predict=1, top_logprobs=TOP_N, stop=()))
            hits = [t for t in top if t and rest.startswith(t)]
            if hits:
                tok = max(hits, key=len)                   # longest listed token that continues the text
                total += top[tok]
            else:                                          # true token not in the top 20: floor, advance a piece
                tok = WORD_PIECE.match(rest).group(0)
                total += min(top.values()) if top else math.log(1e-6)
                floored += 1
            prompt, rest, steps = prompt + tok, rest[len(tok):], steps + 1
        return Score(total, steps, floored)

    # ---- the signals --------------------------------------------------------------------
    def generate(self, user, n_predict=48, one_line=True):
        """Instruction -> text (thinking off). one_line=False keeps every line (decomposition)."""
        resp = self.complete(render_qwen(user), n_predict=n_predict,
                             stop=("<|im_end|>", "\n") if one_line else ("<|im_end|>",))
        text = re.sub(r"<think>.*?</think>", "", resp.get("response", ""), flags=re.S).strip()
        return text.split("\n")[0].strip() if one_line else text

    def answer(self, question, passages, conversation=None, n_predict=24):
        resp = self.complete(rag_prompt(question, passages, conversation), n_predict=n_predict)
        return clean(resp.get("response", "")), self.timings(resp)

    def grounded_p_idk(self, question, passages, conversation=None):
        return self.score(rag_prompt(question, passages, conversation), IDK)

    def closed_book(self, question, n_predict=12):
        prompt = render_qwen(CLOSED_BOOK_INSTRUCTION.format(question=question))
        resp = self.complete(prompt, n_predict=n_predict)
        return clean(resp.get("response", "")), self.score(prompt, IDK)

    def tier2(self, question, passages, conversation=None):
        """Raw tier-2 (+ the closed-book answer for tier 3) in learn_v3 row format."""
        # EntityFamiliarity (mean log-prob of the entity name) was dropped: on Kaggle it rated an obscure
        # multi-token name MORE familiar than "Paris" (later sub-tokens are easy; top-20 flooring clips the hard one).
        raw, det = {}, {}
        cb_answer, cb = self.closed_book(question)
        raw["closed_book_p_idk"] = cb.prob
        g = self.grounded_p_idk(question, passages, conversation)
        raw["grounded_p_idk"] = g.prob
        det.update({"closed_book_answer": cb_answer, "floored_tokens": cb.floored + g.floored})
        return {"raw": raw, "details": det}


def parametric_agreement(closed_book_answer: str, extractive_span: Optional[str]) -> Optional[str]:
    """Tier 3: Agree / NoParametric / Disagree (None if there is no extractive span to compare)."""
    if not closed_book_answer or IDK.lower() in closed_book_answer.lower():
        return "NoParametric"
    if not extractive_span:
        return None
    from signals_v3 import _token_f1, norm
    a, b = norm(closed_book_answer), norm(extractive_span)
    return "Agree" if (a in b or b in a or _token_f1(a, b) >= 0.5) else "Disagree"
