DEFAULT_WEIGHTS = {"coverage": 0.40, "content": 0.20, "level": 0.15, "apriori": 0.10, "cluster": 0.05,
                   "popularity": 0.05, "cf": 0.05}


COLD_WEIGHTS = {"popularity": 0.8, "level": 0.2}


WEIGHTS_FILE = Path(__file__).resolve().parents[2] / "artifacts" / "recsys_weights.json"


def default_weights() -> dict[str, float]:
    try:
        w = json.loads(WEIGHTS_FILE.read_text())["weights"]
        return {k: float(w.get(k, 0.0)) for k in DEFAULT_WEIGHTS}
    except (OSError, ValueError, KeyError):
        return dict(DEFAULT_WEIGHTS)


def blend(comp: dict[str, np.ndarray], weights: dict[str, float]) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    w = {k: weights.get(k, 0.0) for k in comp}
    total = sum(w.values()) or 1.0
    parts = {k: (w[k] / total) * comp[k] for k in comp if w[k] > 0}
    n = len(next(iter(comp.values())))
    return (sum(parts.values()) if parts else np.zeros(n)), parts


def mmr_order(rel: np.ndarray, X, k: int, lam: float, valid: np.ndarray | None = None) -> list[int]:
    valid = np.ones(len(rel), bool) if valid is None else valid
    rel = np.where(valid, rel, -np.inf)
    cand = [int(i) for i in np.argsort(-rel)[: max(k * 5, 30)] if valid[i]]
    r = np.zeros(len(rel))
    r[valid] = minmax(rel[valid])
    picked: list[int] = []
    while cand and len(picked) < k:
        if not picked:
            best = cand[0]
        else:
            S = (X[cand] @ X[picked].T).toarray()
            best = cand[int(np.argmax(lam * r[cand] - (1 - lam) * S.max(axis=1)))]
        picked.append(best)
        cand.remove(best)
    return picked


class HybridRecommender(Recommender):
    name = "hybrid"

    def __init__(self, catalog: Catalog, weights: dict[str, float] | None = None,
                 interactions: Interactions | None = None, diversity: float = 0.0):
        super().__init__(catalog)
        self.weights = dict(weights or DEFAULT_WEIGHTS)
        self.diversity = diversity
        self.coverage = CoverageRecommender(catalog)
        self.content = ContentRecommender(catalog)
        self.popularity = PopularityRecommender(catalog, interactions)
        self.apriori = AprioriRecommender(catalog)
        self.clusters = ClusterRecommender(catalog)
        self.cf = ItemCF(catalog, interactions) if interactions is not None and interactions.n_users >= 5 else None
        self._parts: dict[str, np.ndarray] = {}

    def components(self, profile: UserProfile) -> dict[str, np.ndarray]:
        lvl = np.array([level_fit(profile.level_index, l) for l in self.catalog.level])
        comp = {"popularity": minmax(self.popularity.scores(profile)), "level": lvl}
        if profile.is_cold:
            return comp
        comp.update(coverage=minmax(self.coverage.scores(profile)), content=minmax(self.content.scores(profile)),
                    apriori=minmax(self.apriori.scores(profile)), cluster=minmax(self.clusters.scores(profile)))
        if self.cf is not None and profile.liked:
            comp["cf"] = minmax(self.cf.scores(profile))
        return comp

    def scores(self, profile: UserProfile) -> np.ndarray:
        comp = self.components(profile)
        s, self._parts = blend(comp, COLD_WEIGHTS if profile.is_cold else self.weights)
        return s

    def parts_for(self, i: int) -> dict[str, float]:
        return {k: float(v[i]) for k, v in self._parts.items()}

    def recommend(self, profile, k=10, exclude=(), diversity: float | None = None):
        diversity = self.diversity if diversity is None else diversity
        if diversity <= 0:
            return super().recommend(profile, k, exclude)
        s = self.scores(profile)
        valid = np.array([j.id not in exclude for j in self.catalog.jobs])
        order = mmr_order(s, self.catalog.X, k, 1.0 - diversity, valid)
        parts = self._parts
        out = []
        prof = profile.proficiency()
        from .base import Rec, explain
        for rank, i in enumerate(order, 1):
            job = self.catalog.jobs[i]
            _, met, missing = requirement_fit(job, prof)
            rec = Rec(job=job, score=float(s[i]), matched=met, missing=missing, rank=rank,
                      parts={n: float(v[i]) for n, v in parts.items()})
            rec.reasons = explain(rec, profile)
            out.append(rec)
        return out
