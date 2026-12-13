def apriori(transactions: list, min_support: float = 0.05, max_len: int = 3) -> dict[frozenset, float]:
    tx = [frozenset(t) for t in transactions]
    n = len(tx)
    if n == 0:
        return {}
    counts = Counter(i for t in tx for i in t)
    level = {frozenset([i]): c / n for i, c in counts.items() if c / n >= min_support}
    frequent = dict(level)
    k = 2
    while level and k <= max_len:
        prev = list(level)
        cands = set()
        for a, b in combinations(prev, 2):
            u = a | b
            if len(u) == k and all(frozenset(s) in level for s in combinations(u, k - 1)):
                cands.add(u)
        cnt: Counter = Counter()
        keep = {i for s in level for i in s}
        for t in tx:
            items = sorted(t & keep)
            if len(items) < k:
                continue
            for c in combinations(items, k):
                fc = frozenset(c)
                if fc in cands:
                    cnt[fc] += 1
        level = {c: v / n for c, v in cnt.items() if v / n >= min_support}
        frequent.update(level)
        k += 1
    return frequent


def association_rules(frequent: dict[frozenset, float], min_confidence: float = 0.5) -> pd.DataFrame:
    rows = []
    for items, sup in frequent.items():
        if len(items) < 2:
            continue
        for c in items:
            ante = items - {c}
            conf = sup / frequent[ante]
            if conf >= min_confidence:
                rows.append({"antecedent": ante, "consequent": c, "support": sup, "confidence": conf,
                             "lift": conf / frequent[frozenset([c])]})
    cols = ["antecedent", "consequent", "support", "confidence", "lift"]
    df = pd.DataFrame(rows, columns=cols)
    return df.sort_values(["lift", "confidence"], ascending=False).reset_index(drop=True) if len(df) else df


class SkillRules:

    def __init__(self, catalog: Catalog, min_support: float = 0.05, min_confidence: float = 0.5, max_len: int = 3):
        self.frequent = apriori([j.skills for j in catalog.jobs], min_support, max_len)
        self.rules = association_rules(self.frequent, min_confidence)
        self._by_conseq: dict[str, list[tuple[frozenset, float]]] = defaultdict(list)
        for r in self.rules.itertuples():
            self._by_conseq[r.consequent].append((r.antecedent, r.confidence))

    def infer(self, skills: set[str]) -> dict[str, float]:
        out: dict[str, float] = {}
        for cons, rules in self._by_conseq.items():
            if cons in skills:
                continue
            best = max((c for ante, c in rules if ante <= skills), default=0.0)
            if best:
                out[cons] = best
        return out

    def next_skills(self, skills: set[str], k: int = 5) -> list[tuple[str, float]]:
        return sorted(self.infer(skills).items(), key=lambda x: -x[1])[:k]


class AprioriRecommender(Recommender):
    name = "apriori"

    def __init__(self, catalog: Catalog, rules: SkillRules | None = None):
        super().__init__(catalog)
        self.rules = rules or SkillRules(catalog)

    def scores(self, profile: UserProfile) -> np.ndarray:
        have = profile.skill_set()
        if not have:
            return np.zeros(len(self.catalog))
        w = {s: 1.0 for s in have}
        w.update({s: 0.5 * c for s, c in self.rules.infer(have).items()})
        return np.array([sum(w.get(s, 0.0) for s in j.skills) / len(j.skills) if j.skills else 0.0 for j in self.catalog.jobs])
