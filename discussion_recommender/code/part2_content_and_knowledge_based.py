def _prof_vector(profile: UserProfile) -> np.ndarray:
    p = profile.proficiency()
    return np.array([p.get(t, 0.0) for t in TECH_TOPICS])


class ContentRecommender(Recommender):

    def __init__(self, catalog: Catalog, metric: str = "cosine"):
        super().__init__(catalog)
        if metric not in ("cosine", "euclidean", "manhattan"):
            raise ValueError(metric)
        self.metric = metric
        self.name = f"content-{metric}"

    def scores(self, profile: UserProfile) -> np.ndarray:
        doc = profile.document()
        if not doc:
            return np.zeros(len(self.catalog))
        u = self.catalog.vectorizer.transform([doc])
        if self.metric == "cosine":
            return (self.catalog.X @ u.T).toarray().ravel()
        d = (euclidean_distances if self.metric == "euclidean" else manhattan_distances)(u, self.catalog.X).ravel()
        return 1.0 / (1.0 + d)


class CoverageRecommender(Recommender):
    name = "coverage"

    def scores(self, profile: UserProfile) -> np.ndarray:
        prof = profile.proficiency()
        return np.array([requirement_fit(j, prof)[0] for j in self.catalog.jobs])


class KnowledgeBasedRecommender(Recommender):
    name = "knowledge-based"

    def __init__(self, catalog: Catalog, surplus_penalty: float = 0.25):
        super().__init__(catalog)
        self.surplus = surplus_penalty

    def constraints_ok(self, profile: UserProfile) -> np.ndarray:
        ok = np.abs(self.catalog.level - profile.level_index) <= 1
        if profile.locations:
            locs = {l.lower() for l in profile.locations}
            ok &= np.array([j.remote or j.location.lower() in locs for j in self.catalog.jobs])
        if profile.target_role:
            ok &= np.array([j.role == profile.target_role for j in self.catalog.jobs])
        return ok

    def scores(self, profile: UserProfile) -> np.ndarray:
        u = _prof_vector(profile)
        R = self.catalog.R
        diff = R - u
        d = np.where(diff > 0, diff, -diff * self.surplus)
        w = R.sum(axis=1)
        w[w == 0] = 1.0
        sim = 1.0 - (R * d).sum(axis=1) / w
        return sim - (~self.constraints_ok(profile)) * 1.0
