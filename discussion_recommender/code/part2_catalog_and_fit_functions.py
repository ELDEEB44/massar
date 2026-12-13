from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from ..question_bank import TOPIC_LABELS
from .data import Job
from .profile import UserProfile
from .skills import TECH_TOPICS

TAU = 0.6


def label(topic: str) -> str:
    return TOPIC_LABELS.get(topic, topic)


def minmax(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    span = x.max() - x.min() if x.size else 0.0
    return (x - x.min()) / span if span > 1e-12 else np.zeros_like(x)


def requirement_fit(job: Job, prof: dict[str, float], tau: float = TAU) -> tuple[float, list[str], list[str]]:
    total = sum(job.requirements.values()) or 1.0
    got = sum(w * min(1.0, prof.get(t, 0.0) / tau) for t, w in job.requirements.items())
    met = [t for t in job.requirements if prof.get(t, 0.0) >= tau]
    missing = sorted((t for t in job.requirements if prof.get(t, 0.0) < tau),
                     key=lambda t: -(job.requirements[t] * (tau - prof.get(t, 0.0))))
    return got / total, met, missing


def level_fit(user_level: int, job_level: int) -> float:
    d = job_level - user_level
    return {0: 1.0, 1: 0.6, -1: 0.8, 2: 0.2, -2: 0.4}.get(d, 0.0)


@dataclass
class Rec:
    job: Job
    score: float
    parts: dict[str, float] = field(default_factory=dict)
    matched: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)
    rank: int = 0


class Catalog:

    def __init__(self, jobs: list[Job]):
        if not jobs:
            raise ValueError("Catalog needs at least one job")
        self.jobs = jobs
        self.ids = [j.id for j in jobs]
        self.index = {j.id: i for i, j in enumerate(jobs)}
        self.level = np.array([j.level_index for j in jobs])
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True, max_df=0.8)
        self.X = self.vectorizer.fit_transform([j.text for j in jobs])
        self.R = np.array([[j.requirements.get(t, 0.0) for t in TECH_TOPICS] for j in jobs])

    def __len__(self) -> int:
        return len(self.jobs)

    def get(self, job_id: str) -> Job:
        return self.jobs[self.index[job_id]]

    def similar_jobs(self, job_id: str, k: int = 5) -> list[tuple[Job, float]]:
        i = self.index[job_id]
        sims = (self.X @ self.X[i].T).toarray().ravel()
        sims[i] = -1
        return [(self.jobs[j], float(sims[j])) for j in np.argsort(-sims)[:k]]


class Recommender:
    name = "base"

    def __init__(self, catalog: Catalog):
        self.catalog = catalog

    def scores(self, profile: UserProfile) -> np.ndarray:
        raise NotImplementedError

    def recommend(self, profile: UserProfile, k: int = 10, exclude: set[str] | tuple = ()) -> list[Rec]:
        s = self.scores(profile)
        order = np.argsort(-s, kind="stable")
        prof = profile.proficiency()
        out: list[Rec] = []
        for i in order:
            job = self.catalog.jobs[i]
            if job.id in exclude:
                continue
            cov, met, missing = requirement_fit(job, prof)
            rec = Rec(job=job, score=float(s[i]), matched=met, missing=missing, rank=len(out) + 1)
            rec.parts = self.parts_for(int(i))
            rec.reasons = explain(rec, profile)
            out.append(rec)
            if len(out) == k:
                break
        return out

    def parts_for(self, i: int) -> dict[str, float]:
        return {}


def explain(rec: Rec, profile: UserProfile) -> list[str]:
    job, reasons = rec.job, []
    n_req = len(job.requirements)
    if n_req:
        names = []
        for t in rec.matched:
            ev = profile.evidence.get(t)
            names.append(f"{label(t)} (interview {ev['score']:.0f})" if ev else f"{label(t)} (CV)")
        reasons.append(f"You cover {len(rec.matched)} of {n_req} skill areas this job asks for"
                       + (f": {', '.join(names)}." if names else "."))
    if rec.missing:
        top = rec.missing[:2]
        reasons.append("Biggest gaps: " + ", ".join(f"{label(t)} (needed {job.requirements[t]:.1f}, you {profile.proficiency().get(t, 0):.1f})" for t in top) + ".")
    gap = job.level_index - profile.level_index
    if gap == 0:
        reasons.append(f"Level matches ({job.level}).")
    elif gap > 0:
        reasons.append(f"A stretch: this is {job.level}, you are {profile.level}.")
    else:
        reasons.append(f"Below your level: this is {job.level}, you are {profile.level}.")
    return reasons
