from __future__ import annotations

from dataclasses import asdict, dataclass

import torch

from ..nn.decoding import filtered_probs, sample
from ..i18n import QUESTION_AR
from ..question_bank import DIFFICULTY_ORDER, Concept, Question


@dataclass
class Decision:
    action: str
    difficulty: str
    reason: str
    reason_ar: str = ""

    def to_dict(self):
        return asdict(self)


def step(difficulty: str, delta: int) -> str:
    i = DIFFICULTY_ORDER.index(difficulty) if difficulty in DIFFICULTY_ORDER else 1
    return DIFFICULTY_ORDER[max(0, min(len(DIFFICULTY_ORDER) - 1, i + delta))]


def decide(evaluation: dict, difficulty: str, adaptive: bool, is_followup: bool) -> Decision:
    score = evaluation["overall"]
    sig = evaluation.get("signals", {})
    if (sig.get("words", 0) < 8 or sig.get("validity", 1) < 0.4) and not is_followup:
        return Decision("clarify", difficulty, f"Answer was too short or unclear to mark ({sig.get('words', 0)} words), so the question is asked again",
                        f"الإجابة قصيرة أو غير واضحة ({sig.get('words', 0)} كلمة)، لذلك سيُعاد السؤال")
    if score >= 75:
        nxt = step(difficulty, +1) if adaptive else difficulty
        return Decision("harder", nxt, f"Strong answer ({score:.0f}) → " + ("harder question" if nxt != difficulty else "next question at the top level"),
                        f"إجابة قوية ({score:.0f}) ← " + ("سؤال أصعب" if nxt != difficulty else "السؤال التالي في أعلى مستوى"))
    if score >= 50:
        if evaluation.get("missing_concepts") and not is_followup:
            return Decision("followup", difficulty, f"Partial answer ({score:.0f}) → follow-up on {evaluation['missing_concepts'][0]}",
                            f"إجابة جزئية ({score:.0f}) ← سؤال متابعة عن {evaluation['missing_concepts'][0]}")
        return Decision("same", difficulty, f"Partial answer ({score:.0f}) → same difficulty", f"إجابة جزئية ({score:.0f}) ← نفس مستوى الصعوبة")
    nxt = step(difficulty, -1) if adaptive else difficulty
    return Decision("easier", nxt, f"Weak answer ({score:.0f}) → " + ("easier diagnostic question" if nxt != difficulty else "another question at the same level"),
                    f"إجابة ضعيفة ({score:.0f}) ← " + ("سؤال تشخيصي أسهل" if nxt != difficulty else "سؤال آخر في نفس المستوى"))


def followup_question(parent: Question, evaluation: dict, action: str, n: int) -> Question:
    if action == "clarify":
        text = "Let's try that one again in a few full sentences, ideally with an example. " + parent.text
        text_ar = "لنحاول مرة أخرى في بضع جمل كاملة، ويُفضّل مع مثال. " + QUESTION_AR.get(parent.id.split("~")[0], "")
        concepts = parent.concepts
    else:
        missing = evaluation["missing_concepts"][0]
        covered = evaluation.get("covered_concepts") or []
        lead = f"You covered {', '.join(covered[:2])}. " if covered else ""
        text = f"{lead}What about {missing}? How does it fit into your answer?"
        text_ar = (f"تناولت {'، '.join(covered[:2])}. " if covered else "") + f"ماذا عن {missing}؟ كيف يرتبط بإجابتك؟"
        concepts = tuple(c for c in parent.concepts if c.name == missing) or (Concept(missing, (missing.lower(),)),)
    return Question(
        id=f"{parent.id}~{action}{n}", role=parent.role, kind=parent.kind, difficulty=parent.difficulty, topic=parent.topic,
        text=text, concepts=concepts, reference=parent.reference, source=action, meta={"parent": parent.id, "text_ar": text_ar},
    )


FOCUS_BONUS = 1.5


def candidate_logits(cands: list[Question], target: str, covered_topics: set[str], last_topic: str | None, action: str | None,
                     focus_topics: frozenset | set | tuple = ()):
    logits = []
    for q in cands:
        x = 2.0 if q.difficulty == target else (0.6 if abs(DIFFICULTY_ORDER.index(q.difficulty) - DIFFICULTY_ORDER.index(target)) == 1 else 0.0)
        if q.topic not in covered_topics:
            x += 0.6
        if action == "easier" and q.topic == last_topic:
            x += 1.0
        if action == "harder" and q.topic != last_topic:
            x += 0.5
        if q.topic in focus_topics and q.topic not in covered_topics:
            x += FOCUS_BONUS
        logits.append(x)
    return torch.tensor(logits)


def choose_next(cands: list[Question], asked: set[str], target: str, covered_topics: set[str], last_topic: str | None,
                action: str | None, decoding: dict, seed: int, focus_topics: frozenset | set | tuple = ()):
    pool = [q for q in cands if q.id not in asked]
    if not pool:
        return None, []
    logits = candidate_logits(pool, target, covered_topics, last_topic, action, focus_topics)
    gen = torch.Generator().manual_seed(seed)
    votes = max(1, int(decoding.get("votes", 5)))
    draws = [sample(logits, decoding.get("temperature", 0.7), decoding.get("top_k", 3), decoding.get("top_p", 0.9), gen) for _ in range(votes)]
    idx = self_consistent(draws)
    probs = filtered_probs(logits, max(decoding.get("temperature", 0.7), 1e-6), decoding.get("top_k", 3), decoding.get("top_p", 0.9))
    table = [{"id": q.id, "question": q.text, "difficulty": q.difficulty, "topic": q.topic,
              "logit": round(float(l), 2), "prob": round(float(p), 3), "votes": draws.count(i)}
             for i, (q, l, p) in enumerate(zip(pool, logits, probs))]
    return pool[idx], table


def self_consistent(draws: list[int]) -> int:
    counts: dict[int, int] = {}
    for d in draws:
        counts[d] = counts.get(d, 0) + 1
    best = max(counts.values())
    return next(d for d in draws if counts[d] == best)
