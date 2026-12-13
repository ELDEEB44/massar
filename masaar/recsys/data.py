from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import pandas as pd
from pydantic import BaseModel, Field

from ..question_bank import ROLES
from .skills import TECH_TOPICS, extract_skills, topic_strength

# Map each seniority level to a number so we can compare "too senior" vs "too junior".
LEVEL_INDEX = {"Beginner": 0, "Junior": 1, "Mid-level": 2, "Senior": 3}
LEVEL_NAMES = list(LEVEL_INDEX)

# Expected core and secondary topics for each of the 8 job roles.
ROLE_PROFILE: dict[str, dict[str, list[str]]] = {
    "Data Analyst": {"core": ["sql", "data_viz", "statistics"], "secondary": ["business", "ml"]},
    "Data Scientist": {"core": ["ml", "statistics", "sql"], "secondary": ["deep_learning", "data_viz", "mlops"]},
    "AI Engineer": {"core": ["llm", "deep_learning", "backend"], "secondary": ["mlops", "ml", "system_design"]},
    "Machine Learning Engineer": {"core": ["ml", "mlops", "algorithms"], "secondary": ["deep_learning", "backend", "system_design"]},
    "Software Engineer": {"core": ["algorithms", "testing", "system_design"], "secondary": ["backend", "systems", "sql"]},
    "Backend Developer": {"core": ["backend", "sql", "system_design"], "secondary": ["testing", "systems", "mlops"]},
    "Frontend Developer": {"core": ["frontend", "testing", "algorithms"], "secondary": ["backend", "data_viz", "system_design"]},
    "Business Analyst": {"core": ["business", "sql", "data_viz"], "secondary": ["statistics", "system_design"]},
}

ROLE_TITLE_KEYWORDS: list[tuple[str, tuple[str, ...]]] = [
    ("Machine Learning Engineer", ("machine learning engineer", "ml engineer", "mlops engineer")),
    ("AI Engineer", ("ai engineer", "llm engineer", "generative ai", "genai", "nlp engineer", "prompt engineer")),
    ("Data Scientist", ("data scientist", "research scientist", "applied scientist")),
    ("Data Analyst", ("data analyst", "bi analyst", "business intelligence", "reporting analyst", "analytics associate", "analytics analyst")),
    ("Business Analyst", ("business analyst", "systems analyst", "product analyst", "requirements analyst", "business systems")),
    ("Frontend Developer", ("frontend", "front-end", "front end", "ui developer", "react developer", "web developer")),
    ("Backend Developer", ("backend", "back-end", "back end", "api developer", "java developer", "python developer", "php developer", ".net developer")),
    ("Software Engineer", ("software engineer", "software developer", "full stack", "full-stack", "fullstack", "programmer")),
]


class Job(BaseModel):
    """Data model for a single job posting."""

    id: str
    title: str
    company: str = "Unknown"
    location: str = "Remote"
    level: str = "Junior"
    role: str = "Other"
    description: str
    requirements: dict[str, float] = Field(default_factory=dict)  # Topic -> 0..1 required strength.
    skills: list[str] = Field(default_factory=list)               # Exact skill names found in the job text.
    source: str = "csv"                                           # Where this job came from (e.g. csv or synthetic-seed).

    @property
    def text(self) -> str:
        # Full text used by TF-IDF content-based matching.
        return f"{self.title}. {self.description}"

    @property
    def level_index(self) -> int:
        # Numeric seniority (0..3) for level-matching calculations.
        return LEVEL_INDEX.get(self.level, 1)

    @property
    def remote(self) -> bool:
        return "remote" in self.location.lower()


_TITLE_LEVEL_RULES = (
    ("Senior", r"\b(senior|sr\.?|lead|principal|staff|head of)\b"),
    ("Beginner", r"\b(intern|internship|trainee|graduate|entry[- ]level|apprentice)\b"),
    ("Junior", r"\b(junior|jr\.?|associate)\b"),
    ("Mid-level", r"\b(mid|intermediate)[- ]?(level)?\b"),
)


def infer_level(title: str, description: str = "") -> str:
    # Guess seniority from title keywords, then from "X years" in the description.
    t = title.lower()
    for level, pattern in _TITLE_LEVEL_RULES:
        if re.search(pattern, t):
            return level
    desc = description.lower()
    years = [int(y) for y in re.findall(r"(\d{1,2})\s*\+?\s*(?:-\s*\d{1,2}\s*)?years?", desc)]
    if years:
        y = min(years)
        return "Beginner" if y == 0 else "Junior" if y <= 2 else "Mid-level" if y <= 5 else "Senior"
    if re.search(r"entry[- ]level|graduates? (?:are )?welcome|no (?:prior )?experience", desc):
        return "Beginner"
    return "Mid-level"


def infer_role(title: str, requirements: dict[str, float]) -> str:
    # Guess the role from title keywords; if title is vague, score against ROLE_PROFILE topics.
    t = title.lower()
    for role, keywords in ROLE_TITLE_KEYWORDS:
        if any(k in t for k in keywords):
            return role
    if not requirements:
        return "Other"

    def fit(role: str) -> float:
        prof = ROLE_PROFILE[role]
        # Core topics count 100%, secondary topics count 40%.
        return sum(requirements.get(tp, 0) for tp in prof["core"]) + 0.4 * sum(requirements.get(tp, 0) for tp in prof["secondary"])

    best = max(ROLES, key=fit)
    return best if fit(best) >= 0.9 else "Other"


def build_job(id: str, title: str, description: str, company: str = "Unknown", location: str = "Remote",
              level: str | None = None, role: str | None = None, source: str = "csv") -> Job:
    # Turn raw title + description into a clean Job object with extracted skills and topics.
    counts = extract_skills(f"{title}. {description}")
    reqs = topic_strength(counts)
    return Job(
        id=str(id), title=title.strip(), company=company, location=location,
        level=level if level in LEVEL_INDEX else infer_level(title, description),
        role=role if role in ROLES else infer_role(title, reqs),
        description=description.strip(), requirements=reqs, skills=sorted(counts), source=source,
    )


# Possible column header names found in different real-world job CSV files.
COLUMN_ALIASES = {
    "title": ("title", "job_title", "jobtitle", "position", "job_position", "name"),
    "description": ("description", "job_description", "jobdescription", "details", "job_details", "summary"),
    "company": ("company", "company_name", "employer", "organization"),
    "location": ("location", "job_location", "city", "country"),
    "level": ("level", "seniority", "seniority_level", "experience_level"),
    "role": ("role", "category", "job_category"),
    "id": ("id", "job_id", "jobid", "uniq_id", "posting_id"),
}


def _norm(c: str) -> str:
    # Normalize a column header (e.g. "Job Title!" -> "job_title").
    return re.sub(r"[^a-z0-9]+", "_", str(c).strip().lower()).strip("_")


def detect_columns(columns: list[str]) -> dict[str, str]:
    # Automatically match CSV column names to our Job fields.
    normed = {_norm(c): c for c in columns}
    found = {}
    for field, aliases in COLUMN_ALIASES.items():
        for a in aliases:
            if a in normed:
                found[field] = normed[a]
                break
    return found


def load_jobs_csv(path: str | Path, limit: int | None = None, min_skills: int = 1, mapping: dict[str, str] | None = None) -> list[Job]:
    # Load jobs from a CSV file, clean bad rows, and extract skills for each job.
    try:
        df = pd.read_csv(path)
    except UnicodeDecodeError:
        df = pd.read_csv(path, encoding="latin-1")
    cols = {**detect_columns(list(df.columns)), **(mapping or {})}
    if "title" not in cols or "description" not in cols:
        raise ValueError(f"Could not find title/description columns in {list(df.columns)}. Pass mapping=...")
    # Drop missing, too-short (< 40 chars), and duplicate job rows.
    df = df.dropna(subset=[cols["title"], cols["description"]])
    df = df[df[cols["description"]].astype(str).str.len() >= 40]
    df = df.drop_duplicates(subset=[cols["title"], cols["description"]])
    if limit:
        df = df.head(limit)
    jobs = []
    for i, row in enumerate(df.to_dict("records")):
        get = lambda f, default="": str(row.get(cols[f], default)) if f in cols and pd.notna(row.get(cols[f])) else default
        job = build_job(
            id=get("id", f"csv-{i}") or f"csv-{i}", title=get("title"), description=get("description"),
            company=get("company", "Unknown"), location=get("location", "Remote"),
            level=get("level") or None, role=get("role") or None, source=f"csv:{Path(path).name}",
        )
        # Only keep jobs that mention at least `min_skills` recognizable skills.
        if len(job.skills) >= min_skills:
            jobs.append(job)
    return jobs


def catalog_stats(jobs: list[Job]) -> dict:
    # Return summary counts (jobs per role, per level, and topic coverage).
    n = len(jobs)
    if not n:
        return {"jobs": 0}
    return {
        "jobs": n,
        "avg_skills_per_job": round(sum(len(j.skills) for j in jobs) / n, 2),
        "avg_topics_per_job": round(sum(len(j.requirements) for j in jobs) / n, 2),
        "jobs_per_role": dict(Counter(j.role for j in jobs)),
        "jobs_per_level": dict(Counter(j.level for j in jobs)),
        "topic_coverage": {t: sum(1 for j in jobs if t in j.requirements) for t in TECH_TOPICS},
        "sources": sorted({j.source for j in jobs}),
    }


def save_jobs_json(jobs: list[Job], path: str | Path) -> None:
    # Save a list of Job objects to a JSON file.
    Path(path).write_text(json.dumps([j.model_dump() for j in jobs], ensure_ascii=False, indent=1), encoding="utf-8")


def load_jobs_json(path: str | Path) -> list[Job]:
    # Load and validate Job objects back from a JSON file.
    return [Job.model_validate(x) for x in json.loads(Path(path).read_text(encoding="utf-8"))]
