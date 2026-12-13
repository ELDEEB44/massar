from __future__ import annotations

import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import euclidean_distances, manhattan_distances

from .base import Catalog, Recommender, level_fit, minmax, requirement_fit
from .profile import UserProfile
from .skills import TECH_TOPICS


def _prof_vector(profile: UserProfile) -> np.ndarray:
    p = profile.proficiency()
    return np.array([p.get(t, 0.0) for t in TECH_TOPICS])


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
