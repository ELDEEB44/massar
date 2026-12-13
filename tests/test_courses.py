from masaar.recsys import UserProfile
from masaar.recsys.courses import (BANDS, CourseRecommender, apply_feedback, band_of, course_id, level_fit, topic_levels)

CV = ("Built dashboards in Power BI and Tableau, wrote SQL joins and window functions on PostgreSQL, "
      "cleaned data with pandas, ran A/B testing and regression analysis, and trained scikit-learn models.")


def test_bands_and_level_fit():
    assert [band_of(p) for p in (0.0, 0.34, 0.35, 0.64, 0.65, 1.0)] == [0, 0, 1, 1, 2, 2]
    assert level_fit(0, "Beginner") == 1.0
    assert level_fit(0, "Intermediate") > level_fit(1, "Beginner")
    assert level_fit(2, "Beginner") < 0.1
    assert level_fit(1, "All") == 0.7


def test_levels_come_from_evidence_self_and_cv():
    p = UserProfile.from_cv(CV, level="Junior")
    p.evidence = {"ml": {"score": 90.0, "n": 3}}
    lv = topic_levels(p, {"llm": 3})
    assert lv["ml"].source == "interview"
    assert lv["llm"].source == "self" and lv["llm"].band == 2
    assert lv["sql"].source == "cv"
    assert lv["mlops"].source == "assumed" and lv["mlops"].band == 0


def test_cv_claims_count_less_than_proof():
    claimed = UserProfile.from_cv("SQL SQL PostgreSQL joins window functions", level="Junior")
    proven = UserProfile(level="Junior")
    proven.evidence = {"sql": {"score": round(100 * claimed.proficiency()["sql"], 1), "n": 4}}
    assert topic_levels(claimed)["sql"].proficiency < topic_levels(proven)["sql"].proficiency


def test_beginner_gets_beginner_courses_first():
    out = CourseRecommender().recommend(UserProfile(level="Beginner", target_role="Data Analyst"), k=5)
    top = out["recommendations"][0]
    assert top["course"]["level"] in ("Beginner", "All")
    assert top["target_topic"] in ("sql", "data_viz", "statistics")
    assert all(r["course"]["level"] != "Senior" for r in out["recommendations"][:3])


def test_advanced_user_is_not_sent_back_to_basics():
    p = UserProfile(level="Senior", target_role="Data Analyst")
    out = CourseRecommender().recommend(p, self_rated={"sql": 3, "data_viz": 3, "statistics": 3}, k=6)
    for r in out["recommendations"]:
        if r["target_topic"] in ("sql", "data_viz", "statistics"):
            assert r["course"]["level"] != "Beginner"


def test_recommendations_are_diverse_and_exclude_done():
    rec = CourseRecommender()
    p = UserProfile.from_cv(CV, level="Junior", target_role="Data Scientist")
    first = rec.recommend(p, k=8)
    targets = [r["target_topic"] for r in first["recommendations"]]
    assert len(set(targets)) >= 4
    done = [first["recommendations"][0]["id"]]
    again = rec.recommend(p, k=8, done=done)
    assert done[0] not in {r["id"] for r in again["recommendations"]}


def test_every_recommendation_is_explained():
    out = CourseRecommender().recommend(UserProfile(level="Junior", target_role="AI Engineer"), k=5)
    for r in out["recommendations"]:
        kinds = {x["kind"] for x in r["reasons"]}
        assert {"need", "level", "time"} <= kinds


def test_paths_climb_levels_without_repeats():
    out = CourseRecommender().recommend(UserProfile(level="Beginner", target_role="Data Scientist"))
    for steps in out["paths"].values():
        assert [s["band_name"] for s in steps] == list(BANDS)
        ids = [s["course"]["id"] for s in steps if s["course"]]
        assert len(ids) == len(set(ids))
        assert steps[0]["status"] == "now"


def test_focus_topic_takes_over():
    out = CourseRecommender().recommend(UserProfile(level="Junior", target_role="Data Analyst"), focus="llm", k=3)
    assert all("llm" in r["topics"] for r in out["recommendations"][:2])


def test_feedback_moves_level():
    rec = CourseRecommender()
    p = UserProfile(level="Junior", target_role="Data Analyst")
    out = rec.recommend(p, k=3)
    course = next(r for r in rec.resources if r.level == "Beginner" and "sql" in r.topics)
    up = apply_feedback({}, out["levels"], course, "too_easy")
    assert topic_levels(p, up)["sql"].band == 1
    senior = next(r for r in rec.resources if r.level == "Senior" and r.topics == ["statistics", "algorithms"])
    rated = {"statistics": 3}
    levels = {t: v.__dict__ for t, v in topic_levels(p, rated).items()}
    down = apply_feedback(rated, levels, senior, "too_hard")
    assert topic_levels(p, down)["statistics"].band == 1
    assert apply_feedback({"sql": 2}, out["levels"], course, "just_right") == {"sql": 2}
    mid = {t: v.__dict__ for t, v in topic_levels(p, {"sql": 2}).items()}
    assert apply_feedback({"sql": 2}, mid, course, "too_easy") == {"sql": 2}
    hard_for_beginner = next(r for r in rec.resources if r.level == "Senior" and "sql" not in r.topics and "statistics" in r.topics)
    assert apply_feedback({}, out["levels"], hard_for_beginner, "too_hard") == {}


def test_course_ids_are_unique():
    rec = CourseRecommender()
    assert len({course_id(r) for r in rec.resources}) == len(rec.resources)
