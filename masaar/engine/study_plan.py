from __future__ import annotations

from math import ceil


TASK_TYPES = ("learn", "practise", "answer", "review")


def days_for_score(score: float) -> int:
    return 14 if score < 50 else 7


def daily_capacity(daily_minutes: int) -> int:
    return daily_minutes if daily_minutes in (30, 60, 120) else 60


def build_study_mission(report: dict, daily_minutes: int = 60) -> dict:
    score = float(report.get("overall_score", 0))
    days = days_for_score(score)
    capacity = daily_capacity(daily_minutes)

    weak_criteria = sorted(
        (report.get("criterion_averages") or {}).items(),
        key=lambda item: item[1],
    )
    missed = list(report.get("knowledge_gaps") or [])
    weak_topics = list(report.get("study_topics") or [])
    per_question = list(report.get("per_question") or [])

    areas = []
    for concept in missed[:4]:
        areas.append(("concept", concept, f"because you missed {concept}"))
    for topic in weak_topics[:4]:
        areas.append(("topic", topic, f"because this weak topic scored below 70"))
    for criterion, value in weak_criteria[:2]:
        areas.append(("criterion", criterion, f"because your {criterion} average was {value:.0f}"))
    if not areas:
        areas = [("criterion", "communication", "because a balanced interview plan is useful")]

    plan = []
    for day in range(1, days + 1):
        task_count = 2 if capacity == 30 else 3 if capacity == 60 else 4
        tasks = []
        for slot in range(task_count):
            area_index = (day - 1 + slot) % len(areas)
            area_type, area, reason = areas[area_index]
            if day == days and slot == task_count - 1:
                task_type = "answer"
                title = f"Complete a mini-interview retest on {area}"
                minutes = min(25, capacity // task_count)
                linked_concept = area
                weak_question = next(
                    (q for q in per_question if q.get("overall", 100) < 70),
                    None,
                )
                question_number = weak_question["number"] if weak_question else None
            elif slot == 0:
                task_type = "learn"
                title = f"Learn: {area}"
                minutes = min(30, max(10, capacity // task_count))
                linked_concept = area
                question_number = None
            elif slot == 1:
                task_type = "practise"
                title = f"Practise 3 examples of {area}"
                minutes = min(25, max(10, capacity // task_count))
                linked_concept = area
                question_number = None
            else:
                task_type = "review"
                title = f"Review and explain {area} without notes"
                minutes = min(20, max(10, capacity // task_count))
                linked_concept = area
                question_number = None
            tasks.append({
                "type": task_type,
                "title": title,
                "minutes": minutes,
                "area_type": area_type,
                "linked_concept": linked_concept,
                "question_number": question_number,
                "reason": reason,
                "status": "pending",
            })
        plan.append({"day": day, "tasks": tasks})

    estimated_minutes = sum(t["minutes"] for d in plan for t in d["tasks"])
    return {
        "days": days,
        "daily_minutes": capacity,
        "estimated_minutes": estimated_minutes,
        "plan": plan,
        "role": report.get("role"),
        "level": report.get("level"),
    }
