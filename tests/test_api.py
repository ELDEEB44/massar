import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    import os
    db = tmp_path_factory.mktemp("db") / "api.db"
    old = os.environ.get("MASAAR_DB_URL")
    os.environ["MASAAR_DB_URL"] = f"sqlite:///{db}"
    from api import main
    main.services.cache_clear()
    with TestClient(main.app) as c:
        yield c
    main.services.cache_clear()
    if old is None:
        os.environ.pop("MASAAR_DB_URL", None)
    else:
        os.environ["MASAAR_DB_URL"] = old


def profile(**kw):
    base = {"cv_text": "", "level": "Junior", "target_role": "Data Analyst"}
    base.update(kw)
    return base


def test_meta_lists_everything_the_ui_needs(client):
    m = client.get("/api/meta").json()
    assert {"roles", "levels", "topics", "criteria", "bands", "sample_cv", "catalog"} <= set(m)
    assert m["bands"] == ["Beginner", "Intermediate", "Advanced"]
    assert m["catalog"]["courses"] >= 40


def test_jobs_are_ranked_and_explained(client):
    m = client.get("/api/meta").json()
    r = client.post("/api/jobs/recommend", json={"profile": profile(cv_text=m["sample_cv"])}).json()
    assert len(r["jobs"]) == 10
    assert [j["rank"] for j in r["jobs"]] == list(range(1, 11))
    assert all(j["reasons"] and j["focus"] for j in r["jobs"])
    excluded = r["jobs"][0]["id"]
    r2 = client.post("/api/jobs/recommend", json={"profile": profile(cv_text=m["sample_cv"]), "exclude": [excluded]}).json()
    assert excluded not in {j["id"] for j in r2["jobs"]}


def test_courses_follow_level_and_feedback(client):
    r = client.post("/api/courses/recommend", json={"profile": profile()}).json()
    assert r["recommendations"] and r["paths"]
    assert r["levels"]["sql"]["band_name"] == "Beginner"
    first = next(x for x in r["recommendations"] if x["course"]["level"] == "Beginner")
    fb = client.post("/api/courses/feedback", json={"profile": profile(), "course_id": first["id"], "verdict": "too_easy"}).json()
    assert fb["changed"] and all(c["after"] == "Intermediate" for c in fb["changed"])
    again = client.post("/api/courses/recommend", json={"profile": profile(self_rated=fb["self_rated"])}).json()
    moved = fb["changed"][0]["topic"]
    assert again["levels"][moved]["band_name"] == "Intermediate"


def test_unknown_course_feedback_is_404(client):
    r = client.post("/api/courses/feedback", json={"profile": profile(), "course_id": "nope", "verdict": "too_easy"})
    assert r.status_code == 404


def test_interview_round_trip_updates_profile(client):
    s = client.post("/api/interview/start", json={"role": "Data Analyst", "total": 3, "focus_topics": ["sql"]}).json()
    assert s["status"] == "active" and s["question"]["text"]
    for q in ("strong", "partial", "weak"):
        a = client.get(f"/api/interview/{s['id']}/demo/{q}").json()["answer"]
        r = client.post(f"/api/interview/{s['id']}/answer", json={"answer": a, "seconds": 20}).json()
    assert r["state"]["status"] == "completed"
    report = r["state"]["report"]
    assert report["question_count"] == 3 and report["topic_scores"]
    applied = client.post("/api/career/apply", json={"profile": profile(), "session_id": r["state"]["db_id"]}).json()
    assert set(applied["evidence"]) & set(report["topic_scores"])
    d = client.get("/api/dashboard").json()
    assert d["count"] == 1 and d["sessions"][0]["id"] == r["state"]["db_id"]


def test_interview_rejects_empty_answer_and_unknown_role(client):
    s = client.post("/api/interview/start", json={"role": "Data Analyst", "total": 3}).json()
    assert client.post(f"/api/interview/{s['id']}/answer", json={"answer": "   "}).status_code == 422
    assert client.post("/api/interview/start", json={"role": "Astronaut"}).status_code == 422
    assert client.get("/api/interview/doesnotexist").status_code == 404
