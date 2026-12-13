from __future__ import annotations

import json

from pydantic import BaseModel, Field, field_validator

from ..question_bank import BANK, DIFFICULTY_ORDER, TOPICS

SYSTEM = (
    "You are a professional technical interviewer. Ask one clear question at a time, adapted to the candidate's "
    "role, level and the requested difficulty. Never repeat a question that was already asked. "
    "Reply with JSON only, no prose."
)

SCHEMA_HINT = {
    "question": "string, one interview question",
    "topic": f"one of {TOPICS}",
    "difficulty": f"one of {DIFFICULTY_ORDER}",
    "concepts": "3-5 short key concepts a strong answer must mention",
    "reference": "a 1-3 sentence model answer",
}


class GeneratedQuestion(BaseModel):
    question: str = Field(min_length=10, max_length=400)
    topic: str
    difficulty: str
    concepts: list[str] = Field(min_length=2, max_length=6)
    reference: str = Field(min_length=10, max_length=1200)

    @field_validator("topic")
    @classmethod
    def _topic(cls, v):
        if v not in TOPICS:
            raise ValueError(f"unknown topic {v}")
        return v

    @field_validator("difficulty")
    @classmethod
    def _difficulty(cls, v):
        if v not in DIFFICULTY_ORDER:
            raise ValueError(f"unknown difficulty {v}")
        return v


def _examples(role: str, n: int = 2):
    pool = [q for q in BANK if q.role == role] or BANK
    picks = [pool[0], pool[min(len(pool) - 1, 3)]][:n]
    return [
        {"question": q.text, "topic": q.topic, "difficulty": q.difficulty,
         "concepts": [c.name for c in q.concepts], "reference": q.reference}
        for q in picks
    ]


def build_question_prompt(config: dict, history: list[dict], difficulty: str, few_shot: bool, tokenizer,
                          context_budget: int = 1200) -> dict:
    task = (
        f"Role: {config['role']}. Level: {config['level']}. Interview type: {config['kind']}. "
        f"Ask the next question at {difficulty} difficulty.\n"
        f"Return JSON with keys: {json.dumps(SCHEMA_HINT)}"
    )
    examples = ""
    if few_shot:
        examples = "\n\nExamples of good output:\n" + "\n".join(json.dumps(e) for e in _examples(config["role"]))

    fixed = SYSTEM + task + examples
    used = len(tokenizer.tokenize(fixed))
    turns, dropped = [], 0
    for item in reversed(history):
        turn = f"Q: {item['question']}\nA: {item['answer']}\nScore: {item['evaluation']['overall']:.0f}"
        cost = len(tokenizer.tokenize(turn))
        if used + cost > context_budget:
            dropped += 1
            continue
        turns.insert(0, turn)
        used += cost
    convo = ("\n\nInterview so far (oldest first):\n" + "\n---\n".join(turns)) if turns else ""
    user = task + examples + convo
    return {
        "system": SYSTEM,
        "messages": [{"role": "user", "content": user}],
        "stats": {"mode": "few-shot" if few_shot else "zero-shot", "tokens": used, "budget": context_budget,
                  "turns_included": len(turns), "turns_dropped": dropped},
    }


def parse_json(text: str, model: type[BaseModel]) -> BaseModel:
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("no JSON object in reply")
    return model.model_validate(json.loads(text[start: end + 1]))
