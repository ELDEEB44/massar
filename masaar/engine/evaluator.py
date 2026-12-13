from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

import torch

from ..i18n import DIFF_AR, TIPS_AR
from ..nn.moe import CRITERIA, EXPERT_NAMES, FEATURES
from ..question_bank import Question
from .embeddings import calibrate

WEIGHTS = {"technical": 0.25, "relevance": 0.15, "depth": 0.15, "problem_solving": 0.15, "communication": 0.15, "completeness": 0.15}
CRITERION_LABEL = {
    "technical": "Technical accuracy", "relevance": "Relevance", "depth": "Depth",
    "problem_solving": "Problem solving", "communication": "Communication", "completeness": "Completeness",
}
TARGET_WORDS = {
    ("technical", "Easy"): 35, ("technical", "Medium"): 55, ("technical", "Hard"): 75,
    ("behavioral", "Easy"): 60, ("behavioral", "Medium"): 75, ("behavioral", "Hard"): 90,
    ("hr", "Easy"): 45, ("hr", "Medium"): 55, ("hr", "Hard"): 65,
}

STOPWORDS = set(
    "a an the is are was were be been being to of and or in on at for with as by from that this it its i we you they "
    "he she my our your their me us them so because if then than but not no do does did have has had can could would "
    "should will just also into about over under more most very what which who when where why how there here these "
    "those such each other some any all one only after before while both same first then use used using".split()
)
REASONING = ["because", "so that", "therefore", "which means", "this means", "since", "as a result", "trade-off", "tradeoff",
             "however", "instead", "otherwise", "depends", "the reason", "in order to", "that way", "which is why", "if"]
SPECIFIC = ["for example", "for instance", "e.g", "such as", "in my project", "i built", "i used", "in practice", "like when", "in one project", "at my"]
VERIFY = ["test", "verify", "validat", "measur", "monitor", "check", "benchmark", "evaluat", "compar", "metric", "confirm"]
STRUCTURE = ["first", "second", "third", "then", "next", "finally", "after that", "overall", "in short", "to summari",
             "on the other hand", "for example", "also", "step"]
FILLER = ["um", "uh", "i guess", "kind of", "sort of", "stuff", "things like that", "whatever", "not sure", "i don't know",
          "idk", "no idea", "basically", "maybe"]
NEGATION = re.compile(r"\b(don't know|do not know|not sure|no idea|never heard|can't remember|cannot remember|i forgot|not familiar)\b")
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")
WORD = re.compile(r"[A-Za-z][A-Za-z'\-]*")


def clip(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return float(max(lo, min(hi, x)))


def _count(text: str, markers: list[str]) -> int:
    return sum(len(re.findall(r"(?<![a-z0-9])" + re.escape(m), text)) for m in markers)


def _matches(pattern: str, sentence: str) -> bool:
    return re.search(r"(?<![a-z0-9])" + re.escape(pattern), sentence) is not None


def match_concepts(question: Question, answer: str, terms: list | None = None):
    sentences = [s.strip() for s in SENT_SPLIT.split(answer) if s.strip()]
    covered, evidence, missing = [], [], []
    for concept in question.concepts:
        hit = None
        for s in sentences:
            low = s.lower()
            if NEGATION.search(low):
                continue
            if any(_matches(p, low) for p in concept.patterns):
                hit = s
                if terms is not None:
                    for p in concept.patterns:
                        m = re.search(r"(?<![a-z0-9])" + re.escape(p) + r"[a-z0-9\-]*", low)
                        if m:
                            terms.append(s[m.start(): m.end()])
                break
        if hit:
            covered.append(concept.name)
            if hit not in evidence:
                evidence.append(hit if len(hit) <= 180 else hit[:177] + "…")
        else:
            missing.append(concept.name)
    return covered, missing, evidence


@dataclass
class Signals:
    concept_coverage: float = 0.0
    similarity_to_reference: float = 0.0
    similarity_to_question: float = 0.0
    topic_confidence: float = 0.0
    validity: float = 0.0
    length_adequacy: float = 0.0
    reasoning: float = 0.0
    specificity: float = 0.0
    verification: float = 0.0
    structure: float = 0.0
    no_filler: float = 1.0
    sentence_shape: float = 0.0
    words: int = 0
    tokens_per_word: float = 0.0
    covered: list = field(default_factory=list)
    terms: list = field(default_factory=list)
    filler_count: int = 0
    missing: list = field(default_factory=list)
    evidence: list = field(default_factory=list)
    echo: bool = False

    def vector(self) -> list[float]:
        return [getattr(self, f) for f in FEATURES]


def extract_signals(question: Question, answer: str, toolkit) -> Signals:
    text = answer.strip()
    low = " " + text.lower() + " "
    words = WORD.findall(text)
    n = len(words)
    s = Signals(words=n)
    if n == 0:
        s.missing = [c.name for c in question.concepts]
        return s

    s.covered, s.missing, s.evidence = match_concepts(question, text, s.terms)
    s.concept_coverage = len(s.covered) / max(len(question.concepts), 1)

    emb = toolkit.embedder
    s.similarity_to_reference = calibrate(emb, emb.similarity(text, question.reference)) if question.reference else s.concept_coverage
    s.similarity_to_question = calibrate(emb, emb.similarity(text, question.text))
    probs = toolkit.topic_probs(text)
    s.topic_confidence = probs.get(question.topic, max(probs.values()) if probs else 0.5)

    lw = [w.lower() for w in words]
    stop_ratio = sum(w in STOPWORDS for w in lw) / n
    unique_ratio = len(set(lw)) / n if n >= 8 else 1.0
    s.tokens_per_word = toolkit.tokenizer.tokens_per_word(text)
    gib = clip((4.5 - s.tokens_per_word) / 2.0)
    s.validity = clip((stop_ratio - 0.10) / 0.20) * (0.5 + 0.5 * clip((unique_ratio - 0.25) / 0.3)) * (0.5 + 0.5 * gib)

    target = TARGET_WORDS.get((question.kind, question.difficulty), 55)
    s.length_adequacy = clip(n / target)
    s.reasoning = clip(_count(low, REASONING) / 3)
    s.specificity = clip((_count(low, SPECIFIC) + min(len(re.findall(r"\d", text)), 2) * 0.5) / 2)
    s.verification = clip(_count(low, VERIFY) / 1.5)
    s.structure = clip(_count(low, STRUCTURE) / 3)
    s.filler_count = _count(low, FILLER)
    s.no_filler = 1 - clip(s.filler_count / 3)
    sentences = [x for x in SENT_SPLIT.split(text) if x.strip()]
    avg = n / max(len(sentences), 1)
    s.sentence_shape = 1.0 if 7 <= avg <= 30 else (avg / 7 if avg < 7 else clip(1 - (avg - 30) / 30))
    q_words = {w.lower() for w in WORD.findall(question.text)}
    content = [w for w in lw if w not in STOPWORDS]
    overlap = sum(w in q_words for w in content) / max(len(content), 1)
    s.echo = overlap >= 0.8 and n <= 1.5 * len(WORD.findall(question.text))
    if s.echo:
        s.validity *= 0.25
    return s


RUBRIC = {
    "technical": "validity × (0.60·coverage + 0.25·similarity to reference + 0.15·topic confidence)",
    "relevance": "validity × (0.45·topic confidence + 0.35·max(similarity to question, to reference) + 0.20·coverage)",
    "depth": "validity × (0.40·coverage + 0.25·length + 0.20·reasoning + 0.15·specificity)",
    "problem_solving": "validity × (0.35·coverage + 0.30·reasoning + 0.20·verification + 0.15·structure)",
    "communication": "validity × (0.35·sentence shape + 0.30·structure + 0.20·length + 0.15·no filler)",
    "completeness": "validity × (0.70·coverage + 0.30·length)",
}


def rubric_from_features(f: dict) -> dict:
    v = f["validity"]
    sim = max(f["similarity_to_question"], f["similarity_to_reference"])
    raw = {
        "technical": v * (0.60 * f["concept_coverage"] + 0.25 * f["similarity_to_reference"] + 0.15 * f["topic_confidence"]),
        "relevance": v * (0.45 * f["topic_confidence"] + 0.35 * sim + 0.20 * f["concept_coverage"]),
        "depth": v * (0.40 * f["concept_coverage"] + 0.25 * f["length_adequacy"] + 0.20 * f["reasoning"] + 0.15 * f["specificity"]),
        "problem_solving": v * (0.35 * f["concept_coverage"] + 0.30 * f["reasoning"] + 0.20 * f["verification"] + 0.15 * f["structure"]),
        "communication": v * (0.35 * f["sentence_shape"] + 0.30 * f["structure"] + 0.20 * f["length_adequacy"] + 0.15 * f["no_filler"]),
        "completeness": v * (0.70 * f["concept_coverage"] + 0.30 * f["length_adequacy"]),
    }
    return {k: round(100 * clip(x), 1) for k, x in raw.items()}


def overall_score(scores: dict) -> float:
    return round(sum(scores[k] * w for k, w in WEIGHTS.items()), 1)


def _feedback(q: Question, s: Signals, scores: dict):
    strengths, weaknesses, strengths_ar, weaknesses_ar = [], [], [], []

    def good(en, ar):
        strengths.append(en)
        strengths_ar.append(ar)

    def bad(en, ar):
        weaknesses.append(en)
        weaknesses_ar.append(ar)

    if s.covered:
        good("Covered " + ", ".join(s.covered[:3]), "تناولت: " + "، ".join(s.covered[:3]))
    if s.reasoning >= 0.67:
        good("Explained why, not just what", "شرحت السبب، لا المعلومة فقط")
    if s.specificity >= 0.5:
        good("Used a concrete example or specific detail", "استخدمت مثالًا عمليًا أو تفاصيل محددة")
    if s.verification >= 0.67 and q.kind == "technical":
        good("Said how to check or measure the result", "وضّحت كيف تتحقق من النتيجة أو تقيسها")
    if s.structure >= 0.67:
        good("Clear step-by-step structure", "إجابة مرتبة خطوة بخطوة")

    if s.words == 0:
        bad("No answer was given", "لم تُقدَّم إجابة")
    else:
        if s.missing:
            bad("Did not mention " + ", ".join(s.missing[:3]), "لم تذكر: " + "، ".join(s.missing[:3]))
        if s.validity < 0.5:
            bad("Hard to read as an answer: few complete sentences or many unusual words",
                "يصعب قراءتها كإجابة: جمل مكتملة قليلة أو كلمات غير مألوفة كثيرة")
        if s.echo:
            bad("Mostly repeats the question", "الإجابة تكرر السؤال في معظمها")
        if s.length_adequacy < 0.5:
            bad(f"Too short for a {q.difficulty.lower()} question ({s.words} words)",
                f"قصيرة جدًا لسؤال {DIFF_AR.get(q.difficulty, q.difficulty)} ({s.words} كلمة)")
        if s.reasoning < 0.34:
            bad("Stated facts without explaining why", "ذكرت معلومات دون شرح السبب")
        if s.verification < 0.34 and q.kind == "technical" and q.difficulty != "Easy":
            bad("Did not say how to check the result", "لم توضّح كيف تتحقق من النتيجة")
        if s.no_filler < 0.67:
            bad("Hedging or filler words weaken the answer", "كلمات التردد والحشو تُضعف الإجابة")

    weakest = min(scores, key=scores.get)
    tips = {
        "technical": "Name the key concepts explicitly and define each in one sentence.",
        "relevance": "Answer the exact question in your first sentence.",
        "depth": "Go one level deeper: say why it works and when it breaks.",
        "problem_solving": "Walk through assumptions, approach, trade-offs and how you would check the result.",
        "communication": "Use short sentences and signpost your steps (first, then, finally).",
        "completeness": "Before finishing, check you covered every part of the question.",
    }
    improvement, improvement_ar = tips[weakest], TIPS_AR[weakest]
    if s.missing:
        improvement += f" Start with {s.missing[0]}."
        improvement_ar += f" ابدأ بـ {s.missing[0]}."
    followup = (f"You didn't mention {s.missing[0]}. How does it fit into your answer?" if s.missing
                else "Can you give a concrete example from a project?")
    return strengths, weaknesses, improvement, followup, {"strengths_ar": strengths_ar, "weaknesses_ar": weaknesses_ar, "improvement_ar": improvement_ar}


def _explain(s: Signals, scores: dict) -> dict:
    f = asdict(s)
    sim = max(s.similarity_to_question, s.similarity_to_reference)
    n = lambda k: f"{f[k]:.2f}"
    return {
        "technical": f"{n('validity')} × (0.60·{n('concept_coverage')} + 0.25·{n('similarity_to_reference')} + 0.15·{n('topic_confidence')})",
        "relevance": f"{n('validity')} × (0.45·{n('topic_confidence')} + 0.35·{sim:.2f} + 0.20·{n('concept_coverage')})",
        "depth": f"{n('validity')} × (0.40·{n('concept_coverage')} + 0.25·{n('length_adequacy')} + 0.20·{n('reasoning')} + 0.15·{n('specificity')})",
        "problem_solving": f"{n('validity')} × (0.35·{n('concept_coverage')} + 0.30·{n('reasoning')} + 0.20·{n('verification')} + 0.15·{n('structure')})",
        "communication": f"{n('validity')} × (0.35·{n('sentence_shape')} + 0.30·{n('structure')} + 0.20·{n('length_adequacy')} + 0.15·{n('no_filler')})",
        "completeness": f"{n('validity')} × (0.70·{n('concept_coverage')} + 0.30·{n('length_adequacy')})",
    }


def evaluate(question: Question, answer: str, toolkit) -> dict:
    s = extract_signals(question, answer, toolkit)
    feats = {k: getattr(s, k) for k in FEATURES}
    scores = rubric_from_features(feats)
    overall = overall_score(scores)
    strengths, weaknesses, improvement, followup, arabic = _feedback(question, s, scores)

    moe = None
    if toolkit.moe is not None:
        with torch.no_grad():
            y, probs, mask, expert_out, combine = toolkit.moe(torch.tensor([s.vector()], dtype=torch.float32))
        moe_scores = {c: round(float(y[0, i]), 1) for i, c in enumerate(CRITERIA)}
        moe = {
            "scores": moe_scores,
            "overall": overall_score(moe_scores),
            "router": {e: round(float(probs[0, i]), 3) for i, e in enumerate(EXPERT_NAMES)},
            "weights": {e: round(float(combine[0, i]), 3) for i, e in enumerate(EXPERT_NAMES)},
            "selected": [e for i, e in enumerate(EXPERT_NAMES) if mask[0, i] > 0],
            "experts": {e: {c: round(float(expert_out[0, i, j]), 1) for j, c in enumerate(CRITERIA)} for i, e in enumerate(EXPERT_NAMES)},
            "agreement_mae": round(sum(abs(moe_scores[c] - scores[c]) for c in CRITERIA) / len(CRITERIA), 1),
        }

    return {
        **scores,
        "overall": overall,
        "strengths": strengths,
        "weaknesses": weaknesses,
        "missing_concepts": s.missing,
        "covered_concepts": s.covered,
        "matched_terms": sorted(set(s.terms), key=len, reverse=True),
        "evidence": s.evidence,
        "improvement": improvement,
        "followup": followup,
        "model_answer": question.reference,
        "signals": {k: round(v, 3) if isinstance(v, float) else v for k, v in asdict(s).items()},
        "explain": _explain(s, scores),
        "moe": moe,
        "embedding_backend": toolkit.embedder.name,
        **arabic,
    }
