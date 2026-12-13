from __future__ import annotations

import copy
from collections import Counter
from dataclasses import asdict, dataclass, field

from ..question_bank import TOPIC_LABELS
from .data import LEVEL_INDEX
from .skills import LEXICON, SKILL_TOPIC, TECH_TOPICS, extract_skills, topic_strength


@dataclass
class UserProfile:
    """Stores everything we know about the user: CV claims + interview proof."""

    name: str = "Candidate"
    level: str = "Junior"
    target_role: str | None = None
    locations: list[str] = field(default_factory=list)
    cv_text: str = ""
    # What the user claimed on their CV or sliders (topic -> 0..1 score).
    declared: dict[str, float] = field(default_factory=dict)
    # List of exact skill names found in the CV.
    declared_skills: list[str] = field(default_factory=list)
    # What the interview proved (topic -> {"score": 0..100, "n": number of answers}).
    evidence: dict[str, dict] = field(default_factory=dict)
    # Job IDs the user liked/saved.
    liked: list[str] = field(default_factory=list)

    @classmethod
    def from_cv(cls, text: str, **kw) -> "UserProfile":
        # Extract skills from the CV text and convert them into topic scores.
        counts = extract_skills(text)
        return cls(cv_text=text, declared=topic_strength(counts), declared_skills=sorted(counts), **kw)

    @classmethod
    def from_topic_levels(cls, levels: dict[str, float], **kw) -> "UserProfile":
        # Create a profile from manual topic sliders (no CV text needed).
        levels = {t: float(v) for t, v in levels.items() if t in TECH_TOPICS and v > 0}
        heads = [next(iter(LEXICON[t])) for t in levels]
        return cls(declared=levels, declared_skills=heads, **kw)

    def proficiency(self) -> dict[str, float]:
        # Mix CV claims (declared) with interview scores (evidence) into one 0..1 score per topic.
        out = {}
        for t in set(self.declared) | set(self.evidence):
            d = self.declared.get(t, 0.0)
            ev = self.evidence.get(t)
            if ev is None:
                # Only on CV (no interview yet) -> keep the CV score.
                out[t] = d
                continue
            # Scale interview score from 0..100 down to 0..1.
            e = max(0.0, min(1.0, ev["score"] / 100))
            if d <= 0:
                # Proven in interview even though it wasn't on the CV -> give 90% credit.
                out[t] = round(0.9 * e, 3)
            else:
                # Both CV and interview exist -> interview gets 50%..85% weight (more answers = more trust).
                w = min(0.85, 0.5 + 0.1 * ev["n"])
                out[t] = round((1 - w) * d + w * e, 3)
        return out

    def _proven_extras(self, prof: dict[str, float]) -> list[str]:
        # Representative skills for topics proven >= 0.6 in interviews but missing from CV.
        return [
            next(iter(LEXICON[t]))
            for t, p in prof.items()
            if p >= 0.6 and not any(s in LEXICON[t] for s in self.declared_skills)
        ]

    def document(self) -> str:
        # Build a text summary of the user's skills for TF-IDF text matching.
        prof = self.proficiency()
        parts = [self.cv_text]
        for s in self.declared_skills:
            parts.append((" " + s) * (1 + round(2 * prof.get(SKILL_TOPIC[s], 0.3))))
        parts.extend(self._proven_extras(prof))
        return " ".join(parts).strip()

    def skill_set(self) -> set[str]:
        # Return all CV skills plus representative skills for topics proven >= 0.6 in interviews.
        return set(self.declared_skills) | set(self._proven_extras(self.proficiency()))

    @property
    def level_index(self) -> int:
        # Turn level name into a number: Beginner=0, Junior=1, Mid-level=2, Senior=3.
        return LEVEL_INDEX.get(self.level, 1)

    @property
    def is_cold(self) -> bool:
        # True when the user hasn't given a CV, sliders, or interview answers yet (cold start).
        return not self.declared and not self.evidence and not self.cv_text.strip()

    def apply_report(self, report: dict) -> "UserProfile":
        # Return a NEW profile updated with interview results (never edits the old one in place).
        new = copy.deepcopy(self)
        counts = Counter(q.get("topic") for q in report.get("per_question", []))
        for topic, score in (report.get("topic_scores") or {}).items():
            if topic not in TECH_TOPICS:
                continue
            n_new = max(1, counts.get(topic, 1))
            old = new.evidence.get(topic)
            if old:
                total = old["n"] + n_new
                new.evidence[topic] = {"score": round((old["score"] * old["n"] + score * n_new) / total, 1), "n": total}
            else:
                new.evidence[topic] = {"score": round(float(score), 1), "n": n_new}
        return new

    def to_dict(self) -> dict:
        # Convert profile to a plain dictionary (for saving as JSON).
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "UserProfile":
        # Rebuild a UserProfile from a saved dictionary.
        return cls(**d)

    def describe(self, topic: str) -> str:
        # Build a readable explanation string like "SQL: 0.72 (interview 80/100 over 2 answers, CV claims 0.55)".
        p = self.proficiency().get(topic, 0.0)
        ev = self.evidence.get(topic)
        bits = []
        if ev:
            bits.append(f"interview {ev['score']:.0f}/100 over {ev['n']} answer{'s' if ev['n'] != 1 else ''}")
        if topic in self.declared:
            bits.append(f"CV claims {self.declared[topic]:.2f}")
        return f"{TOPIC_LABELS.get(topic, topic)}: {p:.2f}" + (f" ({', '.join(bits)})" if bits else "")
