FOCUS_BONUS = 1.5


def candidate_logits(cands: list[Question], target: str, covered_topics: set[str], last_topic: str | None, action: str | None,
                     focus_topics: frozenset | set | tuple = ()):
    logits = []
    for q in cands:
        x = 2.0 if q.difficulty == target else (0.6 if abs(DIFFICULTY_ORDER.index(q.difficulty) - DIFFICULTY_ORDER.index(target)) == 1 else 0.0)
        if q.topic not in covered_topics:
            x += 0.6
        if action == "easier" and q.topic == last_topic:
            x += 1.0
        if action == "harder" and q.topic != last_topic:
            x += 0.5
        if q.topic in focus_topics and q.topic not in covered_topics:
            x += FOCUS_BONUS
        logits.append(x)
    return torch.tensor(logits)
