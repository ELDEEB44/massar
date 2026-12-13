from pathlib import Path

from masaar.engine.study_plan import build_study_mission
from masaar.resources import TOPIC_KEYS, load_resources, match_resources
from masaar.store import Store


def _report(score=45):
    return {
        "overall_score": score,
        "role": "Data Analyst",
        "level": "Junior",
        "criterion_averages": {"technical": 35, "relevance": 60, "depth": 50, "problem_solving": 55, "communication": 65, "completeness": 58},
        "knowledge_gaps": ["nulls", "left join"],
        "study_topics": ["SQL"],
        "topic_scores": {"sql": 42, "statistics": 68},
        "per_question": [{"number": 3, "overall": 38}],
    }


def test_low_score_creates_fourteen_day_mission():
    mission = build_study_mission(_report(45), 120)
    assert mission["days"] == 14
    assert mission["daily_minutes"] == 120
    assert len(mission["plan"]) == 14
    assert all(2 <= len(day["tasks"]) <= 4 for day in mission["plan"])
    assert mission["estimated_minutes"] <= 14 * 120


def test_mission_is_ordered_by_weak_areas_and_explainable():
    mission = build_study_mission(_report(75), 30)
    assert mission["days"] == 7
    first = mission["plan"][0]["tasks"][0]
    assert first["linked_concept"] == "nulls"
    assert "because" in first["reason"]
    assert mission["plan"][-1]["tasks"][-1]["type"] == "answer"


def test_resource_catalogue_covers_every_topic_with_three_entries():
    resources = load_resources()
    assert resources
    for topic in TOPIC_KEYS:
        assert sum(topic in resource.topics for resource in resources) >= 3, topic
    assert all(resource.free for resource in resources)


def test_resource_matching_prefers_language_and_avoids_duplicates():
    resources = load_resources()
    matches = match_resources(resources, ["sql"], "Junior", "ar", limit=6)
    assert 1 <= len(matches) <= 6
    assert len({str(resource.url) for resource in matches}) == len(matches)


def test_study_mission_persistence_and_task_status(tmp_path):
    store = Store(f"sqlite:///{tmp_path / 'study.db'}")
    sid = store.create_session({
        "candidate": "Test", "role": "Data Analyst", "level": "Junior",
        "kind": "Technical", "difficulty_mode": "Adaptive", "total": 3,
    }, "Local engine")
    mission = build_study_mission(_report(45), 60)
    mid = store.save_study_mission(sid, mission)
    saved = store.study_mission(sid)
    assert mid > 0
    assert saved["days"] == 14
    task_id = saved["plan"][0]["tasks"][0]["id"]
    store.set_task_status(task_id, "done")
    updated = store.study_mission(sid)
    assert updated["done"] == 1
    assert updated["progress"] > 0


def test_report_confidence_is_measured_from_moe_gap():
    from masaar.engine.report import build_report
    report = build_report({
        "config": {
            "candidate": "Test", "role": "Data Analyst", "level": "Junior",
            "kind": "Technical", "difficulty_mode": "Adaptive",
        },
        "history": [{
            "number": 1,
            "topic": "sql",
            "question_id": "da-m1",
            "question": "Explain SQL joins",
            "answer": "An inner join matches rows.",
            "difficulty": "Medium",
            "source": "bank",
            "mode": "typing",
            "evaluation": {
                "overall": 80,
                "technical": 80, "relevance": 80, "depth": 80,
                "problem_solving": 80, "communication": 80, "completeness": 80,
                "missing_concepts": [], "moe": {"overall": 75, "weights": {}},
            },
            "decision": {"action": "finish", "difficulty": "Medium", "reason": "done", "reason_ar": "انتهى"},
        }],
        "notice": None,
    })
    panel = report["expert_panel"]
    assert panel["agreement_gap"] == 5.0
    assert panel["confidence"] == 95.0
