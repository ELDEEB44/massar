from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, Field, HttpUrl

DATA = Path(__file__).resolve().parent / "data" / "resources.json"
TOPIC_KEYS = (
    "sql", "statistics", "data_viz", "ml", "deep_learning", "llm", "mlops",
    "algorithms", "testing", "systems", "system_design", "backend", "frontend",
    "business", "behavioral", "hr",
)


class Resource(BaseModel):
    title: str = Field(min_length=3)
    provider: str = Field(min_length=2)
    url: HttpUrl
    topics: list[str]
    level: str
    language: str
    format: str
    free: bool = True
    est_hours: float = Field(gt=0)
    last_checked: str | None = None
    verified: bool = False

    @classmethod
    def validate_topics(cls, topics: list[str]) -> list[str]:
        unknown = [topic for topic in topics if topic not in TOPIC_KEYS]
        if unknown:
            raise ValueError(f"unknown topics: {unknown}")
        return topics


def load_resources(path: Path | None = None) -> list[Resource]:
    source = path or DATA
    raw = json.loads(source.read_text(encoding="utf-8"))
    resources = [Resource.model_validate(item) for item in raw]
    for resource in resources:
        resource.topics = Resource.validate_topics(resource.topics)
    return resources


def match_resources(
    resources: list[Resource],
    topics: list[str],
    level: str,
    language: str,
    limit: int = 3,
) -> list[Resource]:
    ordered = []
    preferred_levels = {level, "Beginner", "All"}
    for resource in resources:
        shared = set(resource.topics).intersection(topics)
        if not shared:
            continue
        score = len(shared) * 10
        score += 4 if resource.level in preferred_levels else 0
        score += 3 if resource.language == language else (1 if resource.language == "en" else 0)
        score += 1 if resource.verified else 0
        ordered.append((score, resource))
    ordered.sort(key=lambda item: (-item[0], item[1].provider, item[1].title))
    matches = []
    seen_urls = set()
    for _, resource in ordered:
        url = str(resource.url)
        if url in seen_urls:
            continue
        seen_urls.add(url)
        matches.append(resource)
        if len(matches) >= limit:
            break
    return matches
