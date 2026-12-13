from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def _btn(at, label):
    return next(b for b in at.button if b.label == label)


def _ok(at):
    assert not at.exception, [e.value for e in at.exception]


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setenv("MASAAR_DB_URL", f"sqlite:///{tmp_path / 'ui.db'}")
    at = AppTest.from_file(APP, default_timeout=300)
    at.run()
    _ok(at)
    assert at.session_state.page == 3
    at.radio(key="page").set_value(0).run()
    _ok(at)
    return at


def test_setup_brief_reflects_choices(app):
    assert any("Data Analyst" in m.value and "Interview" in m.value for m in app.markdown)
    assert not any(m.value.lstrip().startswith(":root {") for m in app.markdown)
    assert not any(m.value.lstrip().startswith("--masaar-ink:") for m in app.markdown)
    app.selectbox(key="s_role").set_value("Backend Developer").run()
    assert any("Backend Developer" in m.value for m in app.markdown)


def test_language_toggle_switches_to_arabic_and_back(app):
    _btn(app, "العربية").click().run()
    _ok(app)
    assert app.session_state.lang == "ar"
    assert any("مقابلة" in m.value for m in app.markdown)
    assert any(b.label == "ابدأ المقابلة" for b in app.button)
    _btn(app, "ابدأ المقابلة").click().run()
    _ok(app)
    assert any("ما الفرق" in m.value or "اشرح" in m.value or "كيف" in m.value for m in app.markdown)
    _btn(app, "English").click().run()
    assert app.session_state.lang == "en"


def test_full_interview_with_demo_answers_and_dashboard(app):
    app.slider(key="s_total").set_value(3).run()
    _btn(app, "Start the interview").click().run()
    _ok(app)
    for quality in ["Strong answer", "Partial answer", "Weak answer"]:
        if app.session_state.iv["status"] != "active":
            break
        _btn(app, quality).click().run()
        _ok(app)
        _btn(app, "Submit answer").click().run()
        _ok(app)
    iv = app.session_state.iv
    assert iv["status"] == "completed" and app.session_state.report["question_count"] == 3
    assert iv["history"][0]["evaluation"]["overall"] >= 70
    assert iv["history"][-1]["evaluation"]["overall"] < 40
    assert not any("here is how your" in m.value for m in app.markdown)
    assert any(b.label == "Download report" for b in app.get("download_button"))
    assert any("concept-cloud" in m.value for m in app.markdown)
    assert any("recommendation-list" in m.value for m in app.markdown)
    app.radio(key="page").set_value(1).run()
    _ok(app)
    assert app.dataframe


def test_empty_answer_is_rejected(app):
    _btn(app, "Start the interview").click().run()
    _btn(app, "Submit answer").click().run()
    _ok(app)
    assert app.session_state.iv["history"] == []


def test_end_interview_asks_for_confirmation(app):
    _btn(app, "Start the interview").click().run()
    _btn(app, "End interview").click().run()
    assert any("End now?" in w.value for w in app.warning)
    _btn(app, "Keep answering").click().run()
    assert app.session_state.iv["status"] == "active"
    _btn(app, "End interview").click().run()
    _btn(app, "End and see report").click().run()
    _ok(app)
    assert app.session_state.report["question_count"] == 0


def test_how_it_works_runs_every_stage_in_both_languages(app):
    app.radio(key="page").set_value(2).run()
    _ok(app)
    _btn(app, "▶ Run generation").click().run()
    _ok(app)
    assert app.session_state.kv_result["same"] is True
    _btn(app, "العربية").click().run()
    _ok(app)
    assert any("ماذا يحدث لإجابتك" in m.value for m in app.markdown)


@pytest.fixture
def hub(tmp_path, monkeypatch):
    monkeypatch.setenv("MASAAR_DB_URL", f"sqlite:///{tmp_path / 'hub.db'}")
    at = AppTest.from_file(APP, default_timeout=300)
    at.run()
    _ok(at)
    return at


def _cards(at):
    return [b for b in at.button if b.label == "Interview me for this job"]


def _picks(at):
    return [b for b in at.button if (b.key or "").startswith("career_pick_")]


def test_hub_opens_first_and_says_the_catalogue_is_synthetic(hub):
    assert any("synthetic" in m.value.lower() for m in hub.markdown)
    assert len(_picks(hub)) == 6 and len(_cards(hub)) == 1
    assert any("No skills recognised" in m.value for m in hub.markdown)


def test_hub_cv_to_recommendations_to_focused_interview_and_back(hub):
    hub.text_area(key="career_cv").set_value("SQL joins, Power BI dashboards, A/B testing, statistics and pandas").run()
    _ok(hub)
    assert len(_picks(hub)) == 6 and len(_cards(hub)) == 1
    assert any("Why this job" in m.value for m in hub.markdown)
    _cards(hub)[0].click().run()
    _ok(hub)
    iv = hub.session_state.iv
    assert hub.session_state.page == 0 and iv["status"] == "active" and iv["config"]["focus_topics"]
    assert any("focused on the job you picked" in m.value for m in hub.markdown)
    for _ in range(12):
        if hub.session_state.iv["status"] != "active":
            break
        _btn(hub, "Strong answer").click().run()
        _btn(hub, "Submit answer").click().run()
        _ok(hub)
    assert hub.session_state.iv["status"] == "completed" and hub.session_state.report
    _btn(hub, "Back to the Career Hub to update my profile").click().run()
    _ok(hub)
    assert hub.session_state.page == 3 and not hub.session_state.career_evidence
    _btn(hub, "Add this interview to my profile").click().run()
    _ok(hub)
    assert hub.session_state.career_evidence and hub.session_state.career_iter is not None
    assert any("What the interview changed" in m.value for m in hub.markdown)
    assert len(_picks(hub)) == 6
    assert any("What you claimed vs what you showed" in m.value for m in hub.markdown)
    assert any("NEXT STEP" in m.value for m in hub.markdown)
    _btn(hub, "Close this summary").click().run()
    _ok(hub)
    assert hub.session_state.career_iter is None


def test_hub_selecting_a_job_changes_the_detail_and_not_for_me_hides_it(hub):
    hub.text_area(key="career_cv").set_value("SQL joins, Power BI dashboards, A/B testing, statistics and pandas").run()
    picks = _picks(hub)
    first, second = picks[0].key.removeprefix("career_pick_"), picks[1].key.removeprefix("career_pick_")
    assert hub.session_state.career_sel == first
    picks[1].click().run()
    _ok(hub)
    assert hub.session_state.career_sel == second
    assert any(b.key == f"career_iv_{second}" for b in _cards(hub))
    hub.button(key=f"career_skip_{second}").click().run()
    _ok(hub)
    assert second in hub.session_state.career_dismissed
    assert second not in [b.key.removeprefix("career_pick_") for b in _picks(hub)]
    assert len(_picks(hub)) == 6
    assert hub.session_state.career_sel in {b.key.removeprefix("career_pick_") for b in _picks(hub)}
    _btn(hub, "Show hidden jobs again (1 hidden)").click().run()
    assert hub.session_state.career_dismissed == []


def test_hub_show_all_and_family_filter(hub):
    hub.text_area(key="career_cv").set_value("Python, PyTorch, MLflow, Docker, SQL, statistics").run()
    _btn(hub, "Show all 10 jobs").click().run()
    _ok(hub)
    assert len(_picks(hub)) == 10
    from masaar.career_ui import family_of
    from masaar.recsys import seed_jobs
    by_id = {j.id: j for j in seed_jobs()}
    present = [family_of(by_id[b.key.removeprefix("career_pick_")])[0] for b in _picks(hub)]
    assert len(set(present)) > 1
    target = present[-1]
    hub.radio(key="career_filter").set_value(target).run()
    _ok(hub)
    shown = [by_id[b.key.removeprefix("career_pick_")] for b in _picks(hub)]
    assert shown and all(family_of(j)[0] == target for j in shown) and len(shown) < 10


def test_hub_inputs_survive_a_visit_to_another_page(hub):
    cv = "SQL joins, Power BI dashboards, A/B testing, statistics and pandas"
    hub.text_area(key="career_cv").set_value(cv).run()
    hub.selectbox(key="career_method").set_value("Popularity").run()
    hub.session_state["page"] = 0
    hub.run()
    _ok(hub)
    hub.session_state["page"] = 3
    hub.run()
    _ok(hub)
    assert hub.session_state.career_cv == cv and hub.session_state.career_method == "Popularity"


def test_hub_gap_card_starts_an_interview_on_that_topic(hub):
    hub.text_area(key="career_cv").set_value("SQL joins, Power BI dashboards, A/B testing, statistics and pandas").run()
    gap_buttons = [b for b in hub.button if (b.key or "").startswith("career_gap_")]
    assert gap_buttons
    topic = gap_buttons[0].key.removeprefix("career_gap_")
    gap_buttons[0].click().run()
    _ok(hub)
    assert hub.session_state.page == 0 and hub.session_state.iv["config"]["focus_topics"][0] == topic


def test_route_design_helpers():
    from masaar.career_ui import family_of, level_fit
    from masaar.question_bank import ROLES
    from masaar.recsys import UserProfile, seed_jobs
    from masaar.theme import FAMILIES, ROLE_FAMILY

    assert set(ROLES) <= set(ROLE_FAMILY) and set(ROLE_FAMILY.values()) <= set(FAMILIES)
    jobs = seed_jobs()
    assert all(family_of(j)[0] in FAMILIES for j in jobs)
    junior = UserProfile(level="Junior")
    by_level = {j.level: j for j in jobs}
    assert level_fit(by_level["Junior"], junior) == "ok" and level_fit(by_level["Senior"], junior) == "up" and level_fit(by_level["Beginner"], junior) == "down"


def test_hub_every_method_runs_and_arabic_renders(hub):
    hub.text_area(key="career_cv").set_value("Docker, CI/CD, MLflow, PyTorch, FastAPI").run()
    for method in hub.selectbox(key="career_method").options:
        hub.selectbox(key="career_method").set_value(method).run()
        _ok(hub)
    _btn(hub, "العربية").click().run()
    _ok(hub)
    assert any("مركز المسار" in m.value for m in hub.markdown)


def test_hub_uploaded_catalogue_is_used_and_weights_warning_shown(hub, tmp_path):
    import pandas as pd

    from masaar.recsys import seed_jobs

    jobs = seed_jobs()[:60]
    pd.DataFrame({"title": [j.title for j in jobs], "description": [j.description for j in jobs]}).to_csv(tmp_path / "p.csv", index=False)
    from masaar.recsys.data import load_jobs_csv

    loaded = load_jobs_csv(tmp_path / "p.csv")
    assert len(loaded) == 60
    hub.session_state["career_src"] = "upload:p.csv"
    hub.session_state["career_jobs_json"] = __import__("json").dumps([j.model_dump() for j in loaded])
    hub.run()
    _ok(hub)
    assert any("Catalogue: 60 postings" in m.value for m in hub.markdown)
    assert any("tuned on" in m.value for m in hub.markdown)
    assert not any("synthetic postings generated" in m.value for m in hub.markdown)
