class PopularityRecommender(Recommender):
    name = "popularity"

    def __init__(self, catalog: Catalog, interactions: "Interactions | None" = None):
        super().__init__(catalog)
        if interactions is not None and interactions.n_users:
            m = interactions.matrix(catalog)
            self._s = np.log1p(np.asarray(m.sum(axis=0)).ravel())
        else:
            df = Counter(s for j in catalog.jobs for s in set(j.skills))
            n = len(catalog)
            self._s = np.array([np.mean([df[s] / n for s in j.skills]) if j.skills else 0.0 for j in catalog.jobs])

    def scores(self, profile: UserProfile) -> np.ndarray:
        return self._s.copy()


class Interactions:

    def __init__(self, pairs: list[tuple[str, str]] | None = None):
        self.pairs = list(pairs or [])

    def add(self, user: str, job_id: str) -> None:
        self.pairs.append((user, job_id))

    @property
    def n_users(self) -> int:
        return len({u for u, _ in self.pairs})

    def matrix(self, catalog: Catalog) -> sparse.csr_matrix:
        users = {u: i for i, u in enumerate(sorted({u for u, _ in self.pairs}))}
        rows, cols = [], []
        for u, j in self.pairs:
            if j in catalog.index:
                rows.append(users[u]); cols.append(catalog.index[j])
        m = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(users), len(catalog)))
        m.data[:] = 1.0
        return m


def _liked_vector(profile: UserProfile, catalog: Catalog) -> np.ndarray:
    x = np.zeros(len(catalog))
    for j in profile.liked:
        if j in catalog.index:
            x[catalog.index[j]] = 1.0
    return x


class ItemCF(Recommender):
    name = "item-cf"

    def __init__(self, catalog: Catalog, interactions: Interactions):
        super().__init__(catalog)
        M = interactions.matrix(catalog)
        norms = np.sqrt(np.asarray(M.multiply(M).sum(axis=0)).ravel())
        norms[norms == 0] = 1.0
        Mn = M @ sparse.diags(1.0 / norms)
        self.sim = (Mn.T @ Mn).toarray()
        np.fill_diagonal(self.sim, 0.0)

    def scores(self, profile: UserProfile) -> np.ndarray:
        x = _liked_vector(profile, self.catalog)
        return x @ self.sim if x.any() else np.zeros(len(self.catalog))


class UserCF(Recommender):
    name = "user-cf"

    def __init__(self, catalog: Catalog, interactions: Interactions, k: int = 20):
        super().__init__(catalog)
        self.M = interactions.matrix(catalog).toarray()
        self.k = k

    def scores(self, profile: UserProfile) -> np.ndarray:
        x = _liked_vector(profile, self.catalog)
        if not x.any() or not len(self.M):
            return np.zeros(len(self.catalog))
        sims = self.M @ x / (np.linalg.norm(self.M, axis=1) * np.linalg.norm(x) + 1e-9)
        top = np.argsort(-sims)[: self.k]
        return sims[top] @ self.M[top]


class SVDRecommender(Recommender):
    name = "svd"

    def __init__(self, catalog: Catalog, interactions: Interactions, n_factors: int = 16):
        super().__init__(catalog)
        M = interactions.matrix(catalog)
        k = max(1, min(n_factors, min(M.shape) - 1))
        self.svd = TruncatedSVD(n_components=k, random_state=0).fit(M)

    def scores(self, profile: UserProfile) -> np.ndarray:
        x = _liked_vector(profile, self.catalog)
        if not x.any():
            return np.zeros(len(self.catalog))
        x = x / np.sqrt(x.sum())
        V = self.svd.components_
        return (x @ V.T) @ V
