from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .base import TAU, Catalog, Rec, Recommender, label, requirement_fit
from .data import Job
from .profile import UserProfile
from .skills import TECH_TOPICS


def interview_plan(profile: UserProfile, job: Job, n: int = 6) -> list[str]:
    def prio(t: str) -> float:
        seen = profile.evidence.get(t, {}).get("n", 0)
        return job.requirements[t] * (1.0 - min(1.0, seen / 3.0))
    topics = sorted(job.requirements, key=lambda t: -prio(t))[:n]
    for t in sorted(profile.declared, key=lambda t: -profile.declared[t]):
        if len(topics) >= n:
            break
        if t not in topics:
            topics.append(t)
    return topics


@dataclass
class Movement:
    job: Job
    before: int | None
    after: int | None


@dataclass
class IterationResult:
    before: list[Rec]
    after: list[Rec]
    profile_after: UserProfile
    chosen: Job | None
    chosen_fit_before: float | None
    chosen_fit_after: float | None
    movements: list[Movement] = field(default_factory=list)
    topic_changes: dict[str, tuple[float, float]] = field(default_factory=dict)

    @property
    def entered(self) -> list[Movement]:
        return [m for m in self.movements if m.before is None]

    @property
    def dropped(self) -> list[Movement]:
        return [m for m in self.movements if m.after is None]


def run_iteration(model: Recommender, profile: UserProfile, report: dict, chosen_job_id: str | None = None, k: int = 10) -> IterationResult:
    catalog = model.catalog
    before = model.recommend(profile, k=k)
    new = profile.apply_report(report)
    after = model.recommend(new, k=k)
    rb, ra = {r.job.id: r.rank for r in before}, {r.job.id: r.rank for r in after}
    moves = [Movement(catalog.get(j), rb.get(j), ra.get(j)) for j in dict.fromkeys([*rb, *ra]) if rb.get(j) != ra.get(j)]
    p0, p1 = profile.proficiency(), new.proficiency()
    changes = {t: (p0.get(t, 0.0), p1.get(t, 0.0)) for t in set(p0) | set(p1) if abs(p0.get(t, 0.0) - p1.get(t, 0.0)) > 1e-9}
    chosen = catalog.get(chosen_job_id) if chosen_job_id and chosen_job_id in catalog.index else None
    return IterationResult(before, after, new, chosen,
                           requirement_fit(chosen, p0)[0] if chosen else None,
                           requirement_fit(chosen, p1)[0] if chosen else None, moves, changes)


def skill_gap(recs: list[Rec], profile: UserProfile, top: int = 6) -> list[dict]:
    prof = profile.proficiency()
    agg: dict[str, dict] = {}
    for r in recs:
        for i, t in enumerate(r.missing):
            gap = r.job.requirements[t] * (TAU - prof.get(t, 0.0))
            a = agg.setdefault(t, {"topic": t, "label": label(t), "weight": 0.0, "jobs": 0, "unlocks": 0, "have": prof.get(t, 0.0)})
            a["weight"] += gap / r.rank
            a["jobs"] += 1
            if i == 0:
                a["unlocks"] += 1
    return sorted(agg.values(), key=lambda a: -a["weight"])[:top]


def what_if(model: Recommender, profile: UserProfile, topic: str, target: float = 0.7, k: int = 10) -> dict:
    hypo = UserProfile.from_dict(profile.to_dict())
    hypo.declared = dict(profile.declared)
    hypo.declared[topic] = max(hypo.declared.get(topic, 0.0), target)
    hypo.evidence.pop(topic, None)
    before, after = model.recommend(profile, k=k), model.recommend(hypo, k=k)
    p0, p1 = profile.proficiency(), hypo.proficiency()
    cov0 = float(np.mean([requirement_fit(r.job, p0)[0] for r in before]))
    cov1 = float(np.mean([requirement_fit(r.job, p1)[0] for r in after]))
    ids0 = {r.job.id for r in before}
    return {"topic": topic, "label": label(topic), "coverage_before": cov0, "coverage_after": cov1,
            "new_jobs": [r.job for r in after if r.job.id not in ids0], "after": after}
