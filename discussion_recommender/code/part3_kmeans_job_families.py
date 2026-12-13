class JobClusters:

    def __init__(self, catalog: Catalog, k: int | None = None, k_range=range(4, 13), seed: int = 0):
        self.catalog = catalog
        X = catalog.R
        norms = np.linalg.norm(X, axis=1, keepdims=True)
        self.Xn = X / np.where(norms == 0, 1, norms)
        self.sil: dict[int, float] = {}
        if k is None:
            for kk in k_range:
                if kk < len(catalog):
                    lab = KMeans(kk, n_init=5, random_state=seed).fit_predict(self.Xn)
                    if len(set(lab)) > 1:
                        self.sil[kk] = float(silhouette_score(self.Xn, lab))
            k = max(self.sil, key=self.sil.get) if self.sil else 2
        self.k = k
        self.km = KMeans(k, n_init=10, random_state=seed).fit(self.Xn)
        self.labels = self.km.labels_

    def describe(self, c: int, top: int = 3) -> str:
        w = self.catalog.R[self.labels == c].mean(axis=0)
        from .base import label
        return " + ".join(label(TECH_TOPICS[i]) for i in np.argsort(-w)[:top])

    def purity_vs_roles(self) -> dict[str, float]:
        from sklearn.metrics import adjusted_rand_score
        roles = [j.role for j in self.catalog.jobs]
        pur = sum(Counter(r for r, l in zip(roles, self.labels) if l == c).most_common(1)[0][1]
                  for c in set(self.labels)) / len(roles)
        return {"purity": round(pur, 3), "ari": round(float(adjusted_rand_score(roles, self.labels)), 3), "k": self.k}

    def affinity(self, profile: UserProfile) -> np.ndarray:
        u = _prof_vector(profile)
        n = np.linalg.norm(u)
        C = self.km.cluster_centers_
        if n == 0:
            return np.zeros(self.k)
        return (C @ u) / (np.linalg.norm(C, axis=1) * n + 1e-9)


class ClusterRecommender(Recommender):
    name = "cluster"

    def __init__(self, catalog: Catalog, clusters: JobClusters | None = None):
        super().__init__(catalog)
        self.clusters = clusters or JobClusters(catalog)

    def scores(self, profile: UserProfile) -> np.ndarray:
        aff = self.clusters.affinity(profile)[self.clusters.labels]
        prof = profile.proficiency()
        cov = np.array([requirement_fit(j, prof)[0] for j in self.catalog.jobs])
        return aff + 1e-3 * cov
