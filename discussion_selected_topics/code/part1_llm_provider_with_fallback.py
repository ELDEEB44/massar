from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from abc import ABC, abstractmethod

from ..question_bank import Concept, Question
from .adaptive import choose_next
from .prompts import GeneratedQuestion, build_question_prompt, parse_json


class ProviderError(Exception):
    pass


class QuestionProvider(ABC):
    name = "base"
    label = "Base"

    @abstractmethod
    def next_question(self, ctx: dict) -> tuple[Question | None, dict]:
        pass


class BankProvider(QuestionProvider):
    name = "bank"
    label = "Local engine"

    def next_question(self, ctx):
        q, table = choose_next(ctx["candidates"], ctx["asked"], ctx["target"], ctx["covered_topics"],
                               ctx["last_topic"], ctx["action"], ctx["config"]["decoding"], ctx["seed"], ctx.get("focus_topics", ()))
        return q, {"source": "bank", "candidates": table}


class AnthropicClient:
    url = "https://api.anthropic.com/v1/messages"

    def __init__(self, api_key: str, model: str, timeout: float = 20.0):
        self.api_key, self.model, self.timeout = api_key, model, timeout

    def complete(self, system: str, messages: list[dict], max_tokens: int = 600, temperature: float = 0.7) -> str:
        body = json.dumps({"model": self.model, "max_tokens": max_tokens, "temperature": temperature,
                           "system": system, "messages": messages}).encode()
        req = urllib.request.Request(self.url, data=body, method="POST", headers={
            "content-type": "application/json", "x-api-key": self.api_key, "anthropic-version": "2023-06-01"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read())
        except urllib.error.HTTPError as e:
            raise ProviderError("rate limited" if e.code == 429 else f"HTTP {e.code}") from e
        except (urllib.error.URLError, TimeoutError) as e:
            raise ProviderError(f"network error: {e}") from e
        return "".join(block.get("text", "") for block in data.get("content", []))


class LLMProvider(BankProvider):
    name = "llm"

    def __init__(self, client):
        self.client = client
        self.label = f"LLM · {getattr(client, 'model', 'custom')}"

    def next_question(self, ctx):
        prompt = build_question_prompt(ctx["config"], ctx["history"], ctx["target"], few_shot=True, tokenizer=ctx["tokenizer"])
        asked_texts = {h["question"].strip().lower() for h in ctx["history"]}
        try:
            reply = self.client.complete(prompt["system"], prompt["messages"], temperature=ctx["config"]["decoding"].get("temperature", 0.7))
            g: GeneratedQuestion = parse_json(reply, GeneratedQuestion)
            if g.question.strip().lower() in asked_texts:
                raise ProviderError("model repeated a question")
        except Exception as e:
            q, info = super().next_question(ctx)
            return q, {**info, "fallback_reason": str(e)[:160], "prompt_stats": prompt["stats"]}
        qid = f"llm-{len(ctx['history']) + 1}"
        q = Question(id=qid, role=ctx["config"]["role"], kind="technical" if g.topic not in ("behavioral", "hr") else g.topic,
                     difficulty=g.difficulty, topic=g.topic, text=g.question,
                     concepts=tuple(Concept(c, (c.lower(),) + tuple(w for w in c.lower().split() if len(w) > 4)) for c in g.concepts),
                     reference=g.reference, source="llm")
        return q, {"source": "llm", "prompt_stats": prompt["stats"]}


def get_provider() -> QuestionProvider:
    key = os.getenv("ANTHROPIC_API_KEY")
    if key and os.getenv("MASAAR_PROVIDER", "auto") != "local":
        return LLMProvider(AnthropicClient(key, os.getenv("MASAAR_LLM_MODEL", "claude-haiku-5-5")))
    return BankProvider()
