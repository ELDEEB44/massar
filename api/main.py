from __future__ import annotations

import json
import os
import threading
import time
import uuid
from collections import defaultdict
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from statistics import mean
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from masaar.engine import interview
from masaar.engine.evaluator import CRITERION_LABEL, WEIGHTS
from masaar.engine.providers import get_provider
from masaar.engine.report import build_report
from masaar.engine.toolkit import load_toolkit
from masaar.i18n import CRITERION_AR, DIFF_AR, KIND_AR, LEVEL_AR, QUESTION_AR, ROLE_AR, TOPIC_AR
from masaar.question_bank import BY_ID, KINDS, LEVELS, ROLES, TOPIC_LABELS
from masaar.recsys import (Catalog, HybridRecommender, KnowledgeBasedRecommender, UserProfile, catalog_stats,
                           default_weights, seed_jobs)
from masaar.recsys.base import Rec
from masaar.recsys.courses import BANDS, CourseRecommender, apply_feedback
from masaar.recsys.loop import interview_plan, run_iteration, skill_gap, what_if
from masaar.recsys.skills import TECH_TOPICS
from masaar.store import Store

ROOT = Path(__file__).resolve().parent.parent
WEB_DIST = ROOT / "web" / "dist"
DIFFICULTIES = ["Adaptive", "Easy", "Medium", "Hard"]
FAMILY_OF_ROLE = {"Data Analyst": "data", "Business Analyst": "business", "Data Scientist": "ml", "AI Engineer": "ml",
                  "Machine Learning Engineer": "ml", "Software Engineer": "software", "Backend Developer": "software",
                  "Frontend Developer": "software"}
FAMILIES = {"data": ("Data", "البيانات"), "ml": ("ML & AI", "تعلّم الآلة والذكاء الاصطناعي"),
            "software": ("Software", "البرمجيات"), "business": ("Business", "الأعمال"), "other": ("Other", "أخرى")}
PART_NAMES = {"coverage": ("Skill coverage", "تغطية المهارات"), "content": ("Text similarity", "تشابه النص"),
              "level": ("Level fit", "ملاءمة المستوى"), "apriori": ("Association rules", "قواعد الارتباط"),
              "cluster": ("Job family", "عائلة الوظيفة"), "popularity": ("Popularity", "الشيوع"), "cf": ("Collaborative", "التعاوني")}
SAMPLE_CV = ("Final-year AI Engineering student. Built dashboards in Power BI and Tableau, wrote SQL joins and window functions on PostgreSQL, "
             "cleaned data with pandas, ran A/B testing and regression analysis, and trained scikit-learn models for a course project.")
DEMO_EXTRA = (" For example, in a recent project I applied this step by step, because it directly affects the result, "
              "and I would verify it by testing on a small sample and measuring the outcome before and after.")


class ProfileIn(BaseModel):
    name: str = "Candidate"
    cv_text: str = ""
    level: str = "Junior"
    target_role: str | None = None
    locations: list[str] = Field(default_factory=list)
    evidence: dict[str, dict] = Field(default_factory=dict)
    liked: list[str] = Field(default_factory=list)
    self_rated: dict[str, int] = Field(default_factory=dict)
    done_courses: list[str] = Field(default_factory=list)
    language: Literal["en", "ar"] = "en"
    weekly_hours: float = 5.0

    def to_profile(self) -> UserProfile:
        level = self.level if self.level in LEVELS else "Junior"
        role = self.target_role if self.target_role in ROLES else None
        kw = {"name": self.name or "Candidate", "level": level, "target_role": role, "locations": list(self.locations)}
        p = UserProfile.from_cv(self.cv_text, **kw) if self.cv_text.strip() else UserProfile(**kw)
        p.evidence = {t: {"score": float(v["score"]), "n": int(v["n"])} for t, v in self.evidence.items() if t in TECH_TOPICS}
        p.liked = list(self.liked)
        return p


class JobsIn(BaseModel):
    profile: ProfileIn
    exclude: list[str] = Field(default_factory=list)
    diversity: float = Field(0.0, ge=0.0, le=0.9)
    k: int = Field(10, ge=1, le=30)


class WhatIfIn(BaseModel):
    profile: ProfileIn
    topic: str


class CoursesIn(BaseModel):
    profile: ProfileIn
    k: int = Field(8, ge=1, le=20)
    focus: str | None = None


class FeedbackIn(BaseModel):
    profile: ProfileIn
    course_id: str
    verdict: Literal["too_easy", "just_right", "too_hard"]


class StartIn(BaseModel):
    candidate: str = "Candidate"
    role: str = "Data Analyst"
    level: str = "Junior"
    kind: str = "Technical"
    difficulty_mode: str = "Adaptive"
    total: int = Field(5, ge=3, le=10)
    focus_topics: list[str] | None = None
    job_id: str | None = None


class AnswerIn(BaseModel):
    answer: str
    seconds: float | None = None
    mode: Literal["typing", "speaking"] = "typing"


class ApplyIn(BaseModel):
    profile: ProfileIn
    session_id: int
    job_id: str | None = None


@lru_cache(maxsize=1)
def services():
    return load_toolkit(), get_provider(), Store(os.getenv("MASAAR_DB_URL", f"sqlite:///{ROOT / 'masaar.db'}"))


@lru_cache(maxsize=1)
def recsys():
    cat = Catalog(seed_jobs())
    return cat, HybridRecommender(cat, weights=default_weights()), CourseRecommender()


SESSIONS: dict[str, dict] = {}
LOCK = threading.Lock()


def clean(x):
    return json.loads(json.dumps(x, default=lambda o: float(o) if hasattr(o, "__float__") else str(o)))


def family(role: str) -> str:
    return FAMILY_OF_ROLE.get(role, "other")


def level_gap(job_level_index: int, profile: UserProfile) -> str:
    d = job_level_index - profile.level_index
    return "ok" if d == 0 else "up" if d > 0 else "down"


def job_out(r: Rec, profile: UserProfile) -> dict:
    j = r.job
    prof = profile.proficiency()
    return {
        "id": j.id, "title": j.title, "company": j.company, "location": j.location, "level": j.level, "role": j.role,
        "family": family(j.role), "description": j.description, "skills": j.skills,
        "requirements": j.requirements, "rank": r.rank, "score": round(r.score, 4),
        "parts": {k: round(v, 4) for k, v in r.parts.items() if v > 0},
        "matched": r.matched, "missing": r.missing, "reasons": r.reasons,
        "level_fit": level_gap(j.level_index, profile),
        "have": {t: round(prof.get(t, 0.0), 3) for t in j.requirements},
        "evidence": {t: profile.evidence[t] for t in j.requirements if t in profile.evidence},
        "focus": interview_plan(profile, j, 6),
    }


def public_state(sid: str) -> dict:
    s = SESSIONS[sid]
    iv = s["iv"]
    q = iv["question"] or {}
    base_id = (q.get("id") or "").split("~")[0]
    return clean({
        "id": sid, "db_id": s["db_id"], "status": iv["status"], "number": iv["number"], "total": iv["config"]["total"],
        "difficulty": iv["difficulty"], "adaptive": iv["adaptive"], "config": iv["config"], "notice": iv.get("notice"),
        "job_id": s.get("job_id"),
        "question": None if iv["status"] == "completed" else {
            "text": q.get("text"), "topic": q.get("topic"), "kind": q.get("kind"), "source": q.get("source", "bank"),
            "text_ar": (q.get("meta") or {}).get("text_ar") or QUESTION_AR.get(base_id, ""),
            "fallback": bool((iv.get("question_meta") or {}).get("fallback_reason")),
        },
        "history": iv["history"], "report": s.get("report"),
    })


def demo_answer(q: dict, quality: str) -> str:
    base = BY_ID.get(q["id"].split("~")[0])
    ref = q.get("reference") or (base.reference if base else "")
    if q.get("source") == "followup" and q.get("concepts"):
        concept = q["concepts"][0]["name"]
        sentence = next((s for s in ref.replace(";", ".").split(". ") if any(p in s.lower() for p in q["concepts"][0]["patterns"])), ref)
        strong = f"Good point about {concept}. {sentence.strip().rstrip('.')}. This matters because it changes the result, and I would check it with a quick test."
    else:
        strong = ref + ("" if q.get("kind") in ("behavioral", "hr") else DEMO_EXTRA)
    words = ref.split()
    partial = " ".join(words[: max(8, int(len(words) * 0.45))]).rstrip(",;") + "."
    weak = "I think it is something related to this topic, but honestly I am not sure about the details."
    return {"strong": strong, "partial": partial, "weak": weak}[quality]


@asynccontextmanager
async def lifespan(_: FastAPI):
    threading.Thread(target=lambda: (services(), recsys()), daemon=True).start()
    yield


app = FastAPI(title="Masaar API", version="2.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"], allow_methods=["*"], allow_headers=["*"])


@app.get("/api/health")
def health():
    toolkit, provider, _ = services()
    return {"ok": True, "provider": provider.label, "embedder": toolkit.embedder.name}


@app.get("/api/meta")
def meta():
    cat, _, courses = recsys()
    toolkit, provider, _ = services()
    return {
        "roles": [{"value": r, "en": r, "ar": ROLE_AR.get(r, r), "family": family(r)} for r in ROLES],
        "levels": [{"value": v, "en": v, "ar": LEVEL_AR.get(v, v)} for v in LEVELS],
        "kinds": [{"value": v, "en": v, "ar": KIND_AR.get(v, v)} for v in KINDS],
        "difficulties": [{"value": v, "en": v, "ar": DIFF_AR.get(v, v)} for v in DIFFICULTIES],
        "topics": [{"value": t, "en": TOPIC_LABELS[t], "ar": TOPIC_AR.get(t, TOPIC_LABELS[t]), "tech": t in TECH_TOPICS} for t in TOPIC_LABELS],
        "criteria": [{"value": c, "en": CRITERION_LABEL[c], "ar": CRITERION_AR[c], "weight": WEIGHTS[c]} for c in WEIGHTS],
        "families": {k: {"en": v[0], "ar": v[1]} for k, v in FAMILIES.items()},
        "parts": {k: {"en": v[0], "ar": v[1]} for k, v in PART_NAMES.items()},
        "bands": list(BANDS),
        "sample_cv": SAMPLE_CV,
        "catalog": {"jobs": len(cat), "courses": len(courses.resources), "synthetic": True, **clean(catalog_stats(cat.jobs))},
        "engine": {"provider": provider.label, "embedder": toolkit.embedder.name},
    }


@app.post("/api/profile/analyze")
def analyze(body: ProfileIn):
    p = body.to_profile()
    prof = p.proficiency()
    return {"skills": p.declared_skills, "proficiency": prof, "declared": p.declared, "evidence": p.evidence,
            "is_cold": p.is_cold, "explain": {t: p.describe(t) for t in prof}}


@app.post("/api/jobs/recommend")
def recommend_jobs(body: JobsIn):
    cat, hybrid, _ = recsys()
    p = body.profile.to_profile()
    recs = hybrid.recommend(p, k=body.k, exclude=tuple(body.exclude), diversity=body.diversity)
    gaps = skill_gap(recs, p, top=3) if recs and not p.is_cold else []
    gap_out = []
    for g in gaps:
        w = what_if(hybrid, p, g["topic"], 0.7)
        gap_out.append({**clean(g), "coverage_before": round(w["coverage_before"], 4), "coverage_after": round(w["coverage_after"], 4),
                        "new_jobs": [{"id": j.id, "title": j.title} for j in w["new_jobs"][:3]]})
    next_skills = [] if p.is_cold else [{"skill": s, "confidence": round(c, 3)} for s, c in hybrid.apriori.rules.next_skills(p.skill_set(), 6)]
    n_ok = int(KnowledgeBasedRecommender(cat).constraints_ok(p).sum()) if (p.target_role or p.locations) else None
    return clean({"jobs": [job_out(r, p) for r in recs], "gaps": gap_out, "next_skills": next_skills,
                  "is_cold": p.is_cold, "constraint_matches": n_ok, "catalog_size": len(cat)})


@app.post("/api/jobs/what-if")
def job_what_if(body: WhatIfIn):
    _, hybrid, _ = recsys()
    p = body.profile.to_profile()
    w = what_if(hybrid, p, body.topic, 0.7)
    return clean({"topic": body.topic, "coverage_before": w["coverage_before"], "coverage_after": w["coverage_after"],
                  "new_jobs": [{"id": j.id, "title": j.title} for j in w["new_jobs"]],
                  "after": [job_out(r, p) for r in w["after"][:5]]})


@app.get("/api/jobs/{job_id}")
def job_detail(job_id: str):
    cat, _, _ = recsys()
    if job_id not in cat.index:
        raise HTTPException(404, "Unknown job")
    j = cat.get(job_id)
    return clean({**j.model_dump(), "family": family(j.role),
                  "similar": [{"id": s.id, "title": s.title, "company": s.company, "similarity": round(v, 3)} for s, v in cat.similar_jobs(job_id, 4)]})


@app.post("/api/courses/recommend")
def recommend_courses(body: CoursesIn):
    _, hybrid, courses = recsys()
    p = body.profile.to_profile()
    job_recs = [] if p.is_cold else hybrid.recommend(p, k=10)
    out = courses.recommend(p, job_recs, body.profile.self_rated, body.profile.language, body.profile.weekly_hours,
                            k=body.k, done=body.profile.done_courses, focus=body.focus)
    out["based_on"] = {"target_role": p.target_role, "jobs": [{"id": r.job.id, "title": r.job.title} for r in job_recs[:3]],
                       "interview_topics": sorted(p.evidence), "self_rated": sorted(body.profile.self_rated)}
    return clean(out)


@app.get("/api/courses")
def all_courses():
    _, _, courses = recsys()
    from masaar.recsys.courses import _course_dict
    return [_course_dict(r) for r in courses.resources]


@app.post("/api/courses/feedback")
def course_feedback(body: FeedbackIn):
    _, _, courses = recsys()
    r = courses.by_id.get(body.course_id)
    if r is None:
        raise HTTPException(404, "Unknown course")
    from masaar.recsys.courses import topic_levels
    from dataclasses import asdict
    p = body.profile.to_profile()
    levels = {t: asdict(v) for t, v in topic_levels(p, body.profile.self_rated).items()}
    new = apply_feedback(body.profile.self_rated, levels, r, body.verdict)
    after = {t: asdict(v) for t, v in topic_levels(p, new).items()}
    changed = [{"topic": t, "label": after[t]["label"], "before": levels[t]["band_name"], "after": after[t]["band_name"]}
               for t in r.topics if t in after and after[t]["band"] != levels[t]["band"]]
    return {"self_rated": new, "changed": changed}


@app.post("/api/interview/start")
def start_interview(body: StartIn):
    toolkit, provider, store = services()
    if body.role not in ROLES or body.level not in LEVELS or body.kind not in KINDS or body.difficulty_mode not in DIFFICULTIES:
        raise HTTPException(422, "Unknown role, level, kind or difficulty")
    cfg = {"candidate": (body.candidate or "Candidate").strip() or "Candidate", "role": body.role, "level": body.level,
           "kind": body.kind, "difficulty_mode": body.difficulty_mode, "total": body.total}
    if body.focus_topics is not None:
        cfg["focus_topics"] = [t for t in body.focus_topics if t in TOPIC_LABELS]
    iv = interview.start(cfg, provider, toolkit)
    sid = uuid.uuid4().hex[:12]
    with LOCK:
        SESSIONS[sid] = {"iv": iv, "db_id": store.create_session(iv["config"], provider.label), "job_id": body.job_id,
                         "t0": time.time(), "report": None}
    return public_state(sid)


def _session(sid: str) -> dict:
    if sid not in SESSIONS:
        raise HTTPException(404, "This interview is no longer in memory. Start a new one.")
    return SESSIONS[sid]


def _finish(s: dict) -> None:
    _, _, store = services()
    s["report"] = clean(build_report(s["iv"]))
    store.complete(s["db_id"], s["report"])
    s["iv"]["status"] = "completed"


@app.get("/api/interview/{sid}")
def get_interview(sid: str):
    _session(sid)
    return public_state(sid)


@app.post("/api/interview/{sid}/answer")
def answer(sid: str, body: AnswerIn):
    toolkit, provider, store = services()
    s = _session(sid)
    if s["iv"]["status"] == "completed":
        raise HTTPException(409, "This interview is already finished")
    if not body.answer.strip():
        raise HTTPException(422, "Write an answer first")
    item = interview.submit(s["iv"], body.answer, body.mode, provider, toolkit, seconds=body.seconds)
    store.save_answer(s["db_id"], item)
    if s["iv"]["status"] == "completed":
        _finish(s)
    return {"item": clean(item), "state": public_state(sid)}


@app.post("/api/interview/{sid}/finish")
def finish(sid: str):
    s = _session(sid)
    if not s.get("report"):
        _finish(s)
    return public_state(sid)


@app.get("/api/interview/{sid}/demo/{quality}")
def demo(sid: str, quality: Literal["strong", "partial", "weak"]):
    s = _session(sid)
    return {"answer": demo_answer(s["iv"]["question"], quality)}


@app.post("/api/career/apply")
def apply_interview(body: ApplyIn):
    cat, hybrid, _ = recsys()
    _, _, store = services()
    report = store.report(body.session_id)
    if not report:
        raise HTTPException(404, "No finished report for that interview")
    p = body.profile.to_profile()
    job_id = body.job_id if body.job_id in cat.index else None
    res = run_iteration(hybrid, p, report, job_id)
    return clean({
        "evidence": res.profile_after.evidence,
        "topic_changes": {t: {"before": a, "after": b, "label": TOPIC_LABELS.get(t, t)} for t, (a, b) in res.topic_changes.items()},
        "chosen": {"id": res.chosen.id, "title": res.chosen.title, "fit_before": res.chosen_fit_before, "fit_after": res.chosen_fit_after} if res.chosen else None,
        "movements": [{"id": m.job.id, "title": m.job.title, "before": m.before, "after": m.after} for m in res.movements],
        "before": [{"id": r.job.id, "title": r.job.title, "rank": r.rank} for r in res.before],
        "after": [{"id": r.job.id, "title": r.job.title, "rank": r.rank} for r in res.after],
    })


@app.get("/api/sessions")
def sessions():
    _, _, store = services()
    return clean(store.sessions())


@app.get("/api/sessions/{db_id}/report")
def session_report(db_id: int):
    _, _, store = services()
    r = store.report(db_id)
    if r is None:
        raise HTTPException(404, "No report for that interview")
    return r


@app.get("/api/dashboard")
def dashboard():
    _, _, store = services()
    rows = [r for r in store.sessions() if r["status"] == "completed" and r["overall_score"] is not None]
    reports = [(r, store.report(r["id"])) for r in rows]
    reports = [(r, rep) for r, rep in reports if rep and rep.get("question_count")]
    crit = defaultdict(list)
    topics = defaultdict(list)
    for _, rep in reports:
        for c, v in (rep.get("criterion_averages") or {}).items():
            crit[c].append(v)
        for t, v in (rep.get("topic_scores") or {}).items():
            topics[t].append(v)
    scores = [r["overall_score"] for r, _ in reports]
    return clean({
        "count": len(reports), "average": round(mean(scores), 1) if scores else None, "best": max(scores) if scores else None,
        "trend": [{"id": r["id"], "score": r["overall_score"], "role": r["role"], "at": r["created_at"]} for r, _ in reversed(reports)],
        "criteria": {c: round(mean(v), 1) for c, v in crit.items()},
        "topics": sorted(({"topic": t, "label": TOPIC_LABELS.get(t, t), "score": round(mean(v), 1), "n": len(v)} for t, v in topics.items()),
                         key=lambda x: x["score"]),
        "sessions": [{**r, "verdict": (rep.get("verdict") or {}), "questions": rep.get("question_count")} for r, rep in reports],
    })


if WEB_DIST.exists():
    app.mount("/assets", StaticFiles(directory=WEB_DIST / "assets"), name="assets")

    @app.get("/{path:path}")
    def spa(path: str):
        target = WEB_DIST / path
        if path and target.is_file():
            return FileResponse(target)
        return FileResponse(WEB_DIST / "index.html")
