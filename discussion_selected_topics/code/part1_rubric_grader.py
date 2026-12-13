WEIGHTS = {"technical": 0.25, "relevance": 0.15, "depth": 0.15, "problem_solving": 0.15, "communication": 0.15, "completeness": 0.15}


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
