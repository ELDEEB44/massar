from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field

from ..question_bank import TOPIC_LABELS
from ..resources import Resource, load_resources
from .base import Rec
from .data import ROLE_PROFILE
from .profile import UserProfile

BANDS = ("Beginner", "Intermediate", "Advanced")
COURSE_BAND = {"Beginner": 0, "Intermediate": 1, "Senior": 2, "Advanced": 2}
BAND_EDGES = (0.35, 0.65)
SELF_RATING = {0: 0.0, 1: 0.2, 2: 0.5, 3: 0.8}
EXPERIENCE_PRIOR = {"Beginner": 0.0, "Junior": 0.1, "Mid-level": 0.4, "Senior": 0.5}
SOFT_TOPICS = ("behavioral", "hr")
STEP_FIT = {0: 1.0, 1: 0.6, -1: 0.25, 2: 0.08, -2: 0.03}
OPEN_FIT = 0.7
CLAIM_TRUST = 0.75
FEEDBACK_SHIFT = {"too_easy": 1, "just_right": 0, "too_hard": -1}


def course_id(resource: Resource) -> str:
    return hashlib.sha1(f"{resource.title}|{resource.url}".encode()).hexdigest()[:10]


def band_of(p: float) -> int:
    return 0 if p < BAND_EDGES[0] else 1 if p < BAND_EDGES[1] else 2


def band_floor(b: int) -> float:
    return (0.0, BAND_EDGES[0], BAND_EDGES[1])[max(0, min(2, b))]


def level_fit(user_band: int, course_level: str) -> float:
    if course_level not in COURSE_BAND:
        return OPEN_FIT
    return STEP_FIT.get(COURSE_BAND[course_level] - user_band, 0.0)


@dataclass
class TopicLevel:
    topic: str
    label: str
    proficiency: float
    band: int
    band_name: str
    source: str


@dataclass
class CourseRec:
    id: str
    course: dict
    score: float
    rank: int
    topics: list[str]
    target_topic: str
    level_fit: float
    need: float
    reasons: list[dict] = field(default_factory=list)


@dataclass
class PathStep:
    band: int
    band_name: str
    status: str
    course: dict | None


def topic_levels(profile: UserProfile, self_rated: dict[str, int] | None = None) -> dict[str, TopicLevel]:
    rated = {t: int(v) for t, v in (self_rated or {}).items() if t in TOPIC_LABELS}
    prof = profile.proficiency()
    prior = EXPERIENCE_PRIOR.get(profile.level, 0.1)
    out = {}
    for t in TOPIC_LABELS:
        if t in profile.evidence:
            p, src = prof.get(t, 0.0), "interview"
            if t in rated:
                p, src = 0.75 * p + 0.25 * SELF_RATING[rated[t]], "interview+self"
        elif t in rated:
            p, src = SELF_RATING[rated[t]], "self"
            if t in profile.declared:
                p, src = 0.6 * p + 0.4 * CLAIM_TRUST * prof.get(t, 0.0), "self+cv"
        elif t in prof:
            p, src = CLAIM_TRUST * prof[t], "cv"
        else:
            p, src = (0.0 if t in SOFT_TOPICS else prior), "assumed"
        p = round(max(0.0, min(1.0, p)), 3)
        b = band_of(p)
        out[t] = TopicLevel(t, TOPIC_LABELS[t], p, b, BANDS[b], src)
    return out


def topic_importance(profile: UserProfile, job_recs: list[Rec] | None = None) -> dict[str, float]:
    imp: dict[str, float] = {t: 0.0 for t in TOPIC_LABELS}
    role = ROLE_PROFILE.get(profile.target_role or "")
    if role:
        for t in role["core"]:
            imp[t] = max(imp[t], 1.0)
        for t in role["secondary"]:
            imp[t] = max(imp[t], 0.6)
    if job_recs:
        agg: dict[str, float] = {}
        for r in job_recs:
            for t, w in r.job.requirements.items():
                agg[t] = agg.get(t, 0.0) + w / r.rank
        top = max(agg.values()) if agg else 0.0
        for t, v in agg.items():
            imp[t] = max(imp[t], (0.5 if role else 1.0) * v / top if top else 0.0)
    for t, ev in profile.evidence.items():
        if ev["score"] < 70:
            imp[t] = max(imp[t], 0.7 + 0.3 * (70 - ev["score"]) / 70)
    for t in SOFT_TOPICS:
        imp[t] = max(imp[t], 0.25)
    if not any(v > 0.25 for v in imp.values()):
        for t in profile.declared:
            imp[t] = max(imp[t], 0.5)
    return imp


def topic_need(levels: dict[str, TopicLevel], importance: dict[str, float]) -> dict[str, float]:
    return {t: round(importance.get(t, 0.0) * (1.0 - 0.85 * lv.proficiency), 4) for t, lv in levels.items() if importance.get(t, 0.0) > 0}


def _jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a | b else 0.0


def _course_dict(r: Resource) -> dict:
    d = r.model_dump(mode="json")
    d["id"] = course_id(r)
    d["band"] = BANDS[COURSE_BAND[r.level]] if r.level in COURSE_BAND else "All levels"
    return d


class CourseRecommender:

    def __init__(self, resources: list[Resource] | None = None, diversity: float = 0.3):
        merged: dict[str, Resource] = {}
        for r in (resources if resources is not None else load_resources()):
            cid = course_id(r)
            if cid in merged:
                merged[cid].topics = list(dict.fromkeys([*merged[cid].topics, *r.topics]))
            else:
                merged[cid] = r.model_copy(deep=True)
        self.resources = list(merged.values())
        self.by_id = {course_id(r): r for r in self.resources}
        self.diversity = diversity

    def score(self, r: Resource, levels: dict[str, TopicLevel], need: dict[str, float],
              language: str = "en", weekly_hours: float = 5.0, done: set[str] = frozenset()) -> tuple[float, str, float, float, list[dict]]:
        if course_id(r) in done:
            return 0.0, "", 0.0, 0.0, []
        per = sorted(((need.get(t, 0.0) * level_fit(levels[t].band, r.level), t) for t in r.topics if t in levels), reverse=True)
        if not per or per[0][0] <= 0:
            return 0.0, "", 0.0, 0.0, []
        best, target = per[0]
        base = best + 0.25 * sum(v for v, _ in per[1:3])
        on_target = sum(min(1.0, need.get(t, 0.0) / 0.2) for t in r.topics) / len(r.topics)
        base *= 0.5 + 0.5 * on_target
        lang = 1.15 if r.language == language else (1.0 if r.language == "en" else 0.6)
        trust = 1.0 if r.verified else 0.9
        weeks = r.est_hours / max(0.5, weekly_hours)
        pace = 1.0 if weeks <= 4 else 0.9 if weeks <= 8 else 0.8
        s = base * lang * trust * pace
        lv = levels[target]
        fit = level_fit(lv.band, r.level)
        reasons = [{"kind": "need", "topic": target, "label": lv.label, "importance": round(need[target], 3)},
                   {"kind": "level", "topic": target, "you": lv.band_name, "course": _course_dict(r)["band"],
                    "fit": "open" if r.level not in COURSE_BAND else "match" if fit >= 1.0 else "stretch" if fit >= 0.6 else "review" if fit > 0.1 else "far"},
                   {"kind": "time", "hours": r.est_hours, "weeks": round(weeks, 1), "weekly_hours": weekly_hours}]
        also = [t for _, t in per[1:3] if need.get(t, 0) > 0.1]
        if also:
            reasons.append({"kind": "also", "topics": also, "labels": [levels[t].label for t in also]})
        if r.language == language and language != "en":
            reasons.append({"kind": "language", "language": language})
        return s, target, fit, need[target], reasons

    def recommend(self, profile: UserProfile, job_recs: list[Rec] | None = None, self_rated: dict[str, int] | None = None,
                  language: str = "en", weekly_hours: float = 5.0, k: int = 8, done: list[str] | None = None,
                  focus: str | None = None) -> dict:
        levels = topic_levels(profile, self_rated)
        importance = topic_importance(profile, job_recs)
        if focus and focus in importance:
            importance = {t: (1.0 if t == focus else 0.15 * v) for t, v in importance.items()}
        need = topic_need(levels, importance)
        done_ids = set(done or ())
        scored = []
        pool_all = [r for r in self.resources if not focus or focus in r.topics]
        for r in pool_all:
            s, target, fit, nd, reasons = self.score(r, levels, need, language, weekly_hours, done_ids)
            if s > 0:
                scored.append((s, r, target, fit, nd, reasons))
        scored.sort(key=lambda x: (-x[0], x[1].title))
        top = scored[0][0] if scored else 1.0
        chosen: list[tuple] = []
        pool = list(scored)
        lam = 1.0 - self.diversity
        while pool and len(chosen) < k:
            def mmr(item):
                sim = max((_jaccard(set(item[1].topics), set(c[1].topics)) + (0.5 if item[2] == c[2] else 0.0) for c in chosen), default=0.0)
                return lam * item[0] / top - (1 - lam) * sim
            best = max(pool, key=mmr)
            chosen.append(best)
            pool.remove(best)
        recs = [CourseRec(id=course_id(r), course=_course_dict(r), score=round(s / top, 4), rank=i, topics=list(r.topics),
                          target_topic=t, level_fit=fit, need=nd, reasons=reasons)
                for i, (s, r, t, fit, nd, reasons) in enumerate(chosen, 1)]
        focus_topics = [t for t, _ in sorted(need.items(), key=lambda kv: -kv[1]) if need[t] > 0.05][:4]
        return {
            "levels": {t: asdict(v) for t, v in levels.items()},
            "need": need,
            "recommendations": [asdict(r) for r in recs],
            "paths": {t: [asdict(s) for s in self.path(t, levels[t], language, done_ids)] for t in focus_topics},
            "focus_topics": focus_topics,
        }

    def path(self, topic: str, level: TopicLevel, language: str = "en", done: set[str] = frozenset()) -> list[PathStep]:
        steps, used = [], set()
        for b in range(3):
            pool = [r for r in self.resources if topic in r.topics and COURSE_BAND.get(r.level, -1) == b]
            if not pool:
                pool = [r for r in self.resources if topic in r.topics and r.level not in COURSE_BAND and course_id(r) not in used]
            pool.sort(key=lambda r: (course_id(r) in done, -(len(r.topics) == 1), r.language != language, not r.verified, r.est_hours))
            status = "done" if b < level.band else "now" if b == level.band else "next"
            if pool:
                used.add(course_id(pool[0]))
            steps.append(PathStep(b, BANDS[b], status, _course_dict(pool[0]) if pool else None))
        return steps


def apply_feedback(self_rated: dict[str, int], levels: dict[str, dict], course: Resource, verdict: str) -> dict[str, int]:
    shift = FEEDBACK_SHIFT.get(verdict, 0)
    out = dict(self_rated)
    if not shift:
        return out
    cb = COURSE_BAND.get(course.level)
    for t in course.topics:
        if t not in levels:
            continue
        cur = levels[t]["band"]
        if verdict == "too_easy":
            new_band = min(2, max(cur, cb + 1) if cb is not None else cur + 1)
        else:
            new_band = max(0, min(cur, cb - 1) if cb is not None else cur - 1)
        if new_band == cur:
            continue
        rating = {0: 1, 1: 2, 2: 3}[new_band]
        if new_band == 0 and cb == 0:
            rating = 0
        out[t] = rating
    return out
