from __future__ import annotations

import random

from ..question_bank import Question, candidates
from .adaptive import decide, followup_question
from .evaluator import evaluate

LEVEL_START = {"Beginner": "Easy", "Junior": "Easy", "Mid-level": "Medium", "Senior": "Hard"}
DEFAULT_DECODING = {"temperature": 0.7, "top_k": 3, "top_p": 0.9, "votes": 5}


def _ctx(state, provider, toolkit, action):
    cfg = state["config"]
    return {
        "config": cfg, "candidates": candidates(cfg["role"], cfg["kind"]), "asked": set(state["asked"]),
        "target": state["difficulty"], "covered_topics": {h["topic"] for h in state["history"]},
        "last_topic": state["history"][-1]["topic"] if state["history"] else None, "action": action,
        "seed": cfg["seed"] + state["number"], "history": state["history"], "tokenizer": toolkit.tokenizer,
        "focus_topics": frozenset(cfg.get("focus_topics") or ()),
    }


def start(config: dict, provider, toolkit) -> dict:
    cfg = {**config}
    cfg.setdefault("decoding", dict(DEFAULT_DECODING))
    cfg.setdefault("seed", random.randint(0, 10**6))
    adaptive = cfg["difficulty_mode"] == "Adaptive"
    state = {
        "config": cfg, "adaptive": adaptive, "status": "active", "number": 1,
        "difficulty": LEVEL_START[cfg["level"]] if adaptive else cfg["difficulty_mode"],
        "history": [], "asked": [], "question": None, "question_meta": {}, "notice": None,
    }
    q, meta = provider.next_question(_ctx(state, provider, toolkit, None))
    state["question"], state["question_meta"] = q.to_dict(), meta
    state["asked"].append(q.id)
    return state


def submit(state: dict, answer: str, mode: str, provider, toolkit, seconds: float | None = None) -> dict:
    q = Question.from_dict(state["question"])
    evaluation = evaluate(q, answer, toolkit)
    is_followup = q.source in ("followup", "clarify")
    decision = decide(evaluation, state["difficulty"], state["adaptive"], is_followup)
    item = {
        "number": state["number"], "question_id": q.id, "question": q.text, "topic": q.topic, "kind": q.kind,
        "difficulty": state["difficulty"], "source": q.source, "answer": answer, "mode": mode,
        "question_ar": q.meta.get("text_ar") or "", "seconds": round(seconds, 1) if seconds is not None else None,
        "evaluation": evaluation, "decision": decision.to_dict(),
    }
    state["history"].append(item)

    if state["number"] >= state["config"]["total"]:
        item["decision"] = {"action": "finish", "difficulty": state["difficulty"], "reason": "Last question, interview complete",
                            "reason_ar": "آخر سؤال، انتهت المقابلة"}
        state["status"] = "completed"
        return item

    state["difficulty"] = decision.difficulty
    state["number"] += 1
    if decision.action in ("followup", "clarify"):
        parent = Question.from_dict(state["question"]) if not is_followup else q
        nq = followup_question(parent, evaluation, decision.action, state["number"])
        state["question"], state["question_meta"] = nq.to_dict(), {"source": decision.action}
        return item

    nq, meta = provider.next_question(_ctx(state, provider, toolkit, decision.action))
    if nq is None:
        state["status"] = "completed"
        state["notice"] = "The question bank for this role has no unasked questions left, so the interview ended early."
        return item
    state["question"], state["question_meta"] = nq.to_dict(), meta
    state["asked"].append(nq.id)
    return item
