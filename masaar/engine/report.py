from __future__ import annotations

from collections import Counter, defaultdict
from statistics import mean

from ..i18n import CRITERION_AR, QUESTION_AR, ROLE_AR, STUDY_TIPS_AR, TOPIC_AR
from ..nn.moe import EXPERT_NAMES
from ..question_bank import TOPIC_LABELS
from .evaluator import CRITERION_LABEL, WEIGHTS

TIPS = {
    "technical": "Go back over the concepts behind your weakest answers and explain each one out loud without notes.",
    "relevance": "Answer the exact question in your first sentence, then add the detail.",
    "depth": "Go one level deeper: say why your approach works and when it would break.",
    "problem_solving": "Walk through your assumptions, your approach, the trade-offs, and how you would check the result.",
    "communication": "Give each answer a shape (context, what you did, the result) and keep sentences short.",
    "completeness": "Before you finish, cover edge cases and how you would validate the answer.",
}


def build_report(state: dict) -> dict:
    cfg, history = state["config"], state["history"]
    base = {"candidate": cfg["candidate"], "role": cfg["role"], "level": cfg["level"], "kind": cfg["kind"],
            "difficulty_mode": cfg["difficulty_mode"], "notice": state.get("notice")}
    if not history:
        return {**base, "overall_score": 0.0, "question_count": 0, "criterion_averages": {},
                "summary": "The interview ended before any answer was marked.", "summary_ar": "انتهت المقابلة قبل تقييم أي إجابة.",
                "recommendations": [], "recommendations_ar": []}

    crit = {k: round(mean(h["evaluation"][k] for h in history), 1) for k in WEIGHTS}
    overall = round(mean(h["evaluation"]["overall"] for h in history), 1)
    ranked = sorted(crit, key=crit.get)
    weakest, strongest = ranked[0], ranked[-1]

    gaps = Counter(c for h in history for c in h["evaluation"]["missing_concepts"])
    by_topic = defaultdict(list)
    for h in history:
        by_topic[h["topic"]].append(h["evaluation"]["overall"])
    topic_scores = {t: round(mean(v), 1) for t, v in by_topic.items()}
    study_topics = [TOPIC_LABELS.get(t, t) for t, s in sorted(topic_scores.items(), key=lambda x: x[1]) if s < 70]

    experts = {
        e: round(mean(
            h["evaluation"]["moe"]["weights"].get(e, 0.0)
            for h in history if h["evaluation"].get("moe")
        ), 3)
        for e in EXPERT_NAMES
    } if any(h["evaluation"].get("moe") for h in history) else {}
    moe_overall = [h["evaluation"]["moe"]["overall"] for h in history if h["evaluation"].get("moe")]
    moe_gap = round(mean(abs(h["evaluation"]["overall"] - h["evaluation"]["moe"]["overall"]) for h in history if h["evaluation"].get("moe")), 1) if moe_overall else None
    confidence = round(max(0.0, 100.0 - (moe_gap or 0.0)), 1) if moe_gap is not None else None

    ordered = sorted(history, key=lambda h: h["evaluation"]["overall"])
    plan = [TIPS[c] for c in ranked[:2]]
    if gaps:
        plan.append("Study these concepts next: " + ", ".join(c for c, _ in gaps.most_common(4)) + ".")
    if study_topics:
        plan.append("Review the topics where you scored under 70: " + ", ".join(study_topics[:3]) + ".")
    plan.append(f"Rewrite your answer to question {ordered[0]['number']} using the model answer, then take another {cfg['role']} interview and compare.")
    role_ar = ROLE_AR.get(cfg["role"], cfg["role"])
    plan_ar = [STUDY_TIPS_AR[c] for c in ranked[:2]]
    if gaps:
        plan_ar.append("ذاكر هذه المفاهيم: " + "، ".join(c for c, _ in gaps.most_common(4)) + ".")
    weak_topics_ar = [TOPIC_AR.get(t, t) for t, s in sorted(topic_scores.items(), key=lambda x: x[1]) if s < 70]
    if weak_topics_ar:
        plan_ar.append("راجع الموضوعات التي حصلت فيها على أقل من 70: " + "، ".join(weak_topics_ar[:3]) + ".")
    plan_ar.append(f"أعد كتابة إجابتك عن السؤال {ordered[0]['number']} مستعينًا بالإجابة النموذجية، ثم أجرِ مقابلة {role_ar} جديدة وقارن.")

    if overall >= 80:
        verdict = ("ready", "Interview-ready", "جاهز للمقابلة")
    elif overall >= 65:
        verdict = ("almost", "Almost there", "قريب جدًا")
    elif overall >= 50:
        verdict = ("practise", "Keep practising", "استمر في التدريب")
    else:
        verdict = ("basics", "Build the basics first", "ابدأ بالأساسيات")
    times = [h["seconds"] for h in history if h.get("seconds")]
    return {
        **base,
        "verdict": {"key": verdict[0], "en": verdict[1], "ar": verdict[2]},
        "avg_seconds": round(mean(times), 1) if times else None,
        "overall_score": overall,
        "question_count": len(history),
        "criterion_averages": crit,
        "scores": {"technical": crit["technical"], "communication": crit["communication"],
                   "problem_solving": crit["problem_solving"], "relevance": crit["relevance"]},
        "strongest_area": strongest, "weakest_area": weakest,
        "strongest_answers": [h["number"] for h in ordered[::-1][:2]],
        "weakest_answers": [h["number"] for h in ordered[:2]],
        "knowledge_gaps": [c for c, _ in gaps.most_common(8)],
        "topic_scores": topic_scores,
        "study_topics": study_topics,
        "study_topics_ar": weak_topics_ar,
        "expert_panel": {
            "mean_weights": experts,
            "moe_overall": round(mean(moe_overall), 1) if moe_overall else None,
            "agreement_gap": moe_gap,
            "confidence": confidence,
        },
        "decisions": [{"number": h["number"], **h["decision"]} for h in history],
        "difficulty_path": [h["difficulty"] for h in history],
        "per_question": [
            {"number": h["number"], "question": h["question"], "answer": h["answer"], "difficulty": h["difficulty"],
             "topic": h["topic"], "source": h["source"], "mode": h["mode"], "decision": h["decision"], "seconds": h.get("seconds"),
             "question_ar": h.get("question_ar") or QUESTION_AR.get(h["question_id"].split("~")[0], ""), **h["evaluation"]}
            for h in history
        ],
        "summary": (
            f"You scored {overall:.0f} out of 100 across {len(history)} answers for the {cfg['role']} role. "
            f"Your strongest criterion was {CRITERION_LABEL[strongest].lower()} ({crit[strongest]:.0f}); "
            f"{CRITERION_LABEL[weakest].lower()} needs the most work ({crit[weakest]:.0f})."
        ),
        "recommendations": plan,
        "summary_ar": (
            f"حصلت على {overall:.0f} من 100 في {len(history)} إجابات لوظيفة {role_ar}. "
            f"أقوى معيار لديك {CRITERION_AR[strongest]} ({crit[strongest]:.0f})، "
            f"ويحتاج {CRITERION_AR[weakest]} إلى أكبر قدر من التحسين ({crit[weakest]:.0f})."
        ),
        "recommendations_ar": plan_ar,
    }
