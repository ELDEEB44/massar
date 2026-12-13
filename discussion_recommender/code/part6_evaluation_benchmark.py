class Persona:
    def __init__(self, role: str, level: str, skills: dict[str, float]):
        self.role, self.level, self.skills = role, level, skills


def make_persona(rng: np.random.Generator, roles: list[str] | None = None) -> Persona:
    role = str(rng.choice(roles or list(ROLE_PROFILE)))
    level = str(rng.choice(LEVEL_NAMES, p=[LEVEL_PROBS[l] for l in LEVEL_NAMES]))
    prof = ROLE_PROFILE[role]
    s = {}
    for t in TECH_TOPICS:
        if t in prof["core"]:
            v = rng.uniform(0.6, 0.95)
        elif t in prof["secondary"]:
            v = rng.uniform(0.3, 0.7) if rng.random() < 0.7 else 0.0
        else:
            v = rng.uniform(0.2, 0.5) if rng.random() < 0.12 else 0.0
        s[t] = float(v * LEVEL_SCALE[level])
    return Persona(role, level, s)


def write_cv(p: Persona, rng: np.random.Generator, drop: float = 0.15, junk: float = 0.10, max_skills: int | None = None) -> str:
    listed = []
    for t, v in p.skills.items():
        if v <= 0.15:
            continue
        names = list(LEXICON[t])
        n = min(len(names), 1 + int(v * 3))
        listed += [str(x) for x in rng.choice(names, size=n, replace=False)]
    listed = [s for s in listed if rng.random() > drop]
    allskills = [s for t in TECH_TOPICS for s in LEXICON[t]]
    listed += [str(x) for x in rng.choice(allskills, size=int(rng.binomial(8, junk)), replace=False)]
    rng.shuffle(listed)
    if max_skills is not None:
        listed = listed[:max_skills]
    return f"{FILLER[int(rng.integers(len(FILLER)))]} Skills: {', '.join(listed)}. {FILLER[int(rng.integers(len(FILLER)))]}"


def observed_level(p: Persona, rng: np.random.Generator) -> str:
    i = LEVEL_NAMES.index(p.level)
    if rng.random() > 0.8:
        i = int(np.clip(i + rng.choice([-1, 1]), 0, 3))
    return LEVEL_NAMES[i]


def relevance(p: Persona, jobs: list[Job]) -> np.ndarray:
    li = LEVEL_NAMES.index(p.level)
    rel = np.zeros(len(jobs))
    for i, j in enumerate(jobs):
        base = 3 if j.role == p.role else 2 if j.role in ROLE_ADJACENCY.get(p.role, ()) else 0
        d = abs(j.level_index - li)
        rel[i] = 0 if d >= 2 else max(0, base - d)
    return rel


def simulate_interactions(rng, catalog: Catalog, n_users: int, per_user: int = 6) -> Interactions:
    inter = Interactions()
    for u in range(n_users):
        p = make_persona(rng)
        w = np.exp(1.3 * relevance(p, catalog.jobs))
        w /= w.sum()
        n = 2 + int(rng.poisson(per_user))
        for i in rng.choice(len(catalog), size=n, replace=False, p=w):
            inter.add(f"u{u}", catalog.ids[i])
        for i in rng.choice(len(catalog), size=max(0, int(rng.binomial(n, 0.1))), replace=False):
            inter.add(f"u{u}", catalog.ids[i])
    return inter


def simulate_interview(p: Persona, rng, sigma: float, topics: list[str]) -> dict:
    scores = {t: float(np.clip(100 * p.skills[t] + rng.normal(0, sigma), 0, 100)) for t in topics}
    return {"topic_scores": scores, "per_question": [{"topic": t} for t in topics]}


def ranking_metrics(order, rel: np.ndarray, excluded: set[int], k: int = K) -> dict[str, float]:
    order = [i for i in order if i not in excluded][:k]
    pool = np.array([r for i, r in enumerate(rel) if i not in excluded])
    gains = np.array([2 ** rel[i] - 1 for i in order])
    disc = 1 / np.log2(np.arange(2, len(order) + 2))
    ideal = np.sort(2 ** pool - 1)[::-1][:k]
    idcg = (ideal / np.log2(np.arange(2, len(ideal) + 2))).sum()
    n_rel = int((pool >= 2).sum())
    hits = np.array([rel[i] >= 2 for i in order], dtype=float)
    ap = 0.0
    if n_rel:
        ap = sum(hits[:i + 1].sum() / (i + 1) for i in range(len(hits)) if hits[i]) / min(n_rel, k)
    return {"ndcg": float((gains * disc).sum() / idcg) if idcg else 0.0, "precision": float(hits.mean()) if len(hits) else 0.0,
            "recall": float(hits.sum() / n_rel) if n_rel else 0.0, "map": float(ap), "hit": float(hits.any())}


def rank(model, profile: UserProfile, catalog: Catalog, excluded: set[int], k: int = K) -> list[int]:
    if getattr(model, "diversity", 0) > 0:
        return [catalog.index[r.job.id] for r in model.recommend(profile, k=k, exclude={catalog.ids[i] for i in excluded})]
    return [int(i) for i in np.argsort(-model.scores(profile), kind="stable")]


def bootstrap_ci(x, n: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), (n, len(x)))].mean(axis=1)
    return float(x.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired_diff(a, b, n: int = 2000, seed: int = 0) -> dict[str, float]:
    d = np.asarray(a, float) - np.asarray(b, float)
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), (n, len(d)))].mean(axis=1)
    return {"diff": float(d.mean()), "lo": float(np.percentile(means, 2.5)), "hi": float(np.percentile(means, 97.5)),
            "p_not_better": float((means <= 0).mean())}


class Bench:
    def __init__(self, jobs: list[Job], n_personas: int = 300, n_train_users: int = 400, seed: int = 0):
        self.rng = np.random.default_rng(seed)
        self.seed = seed
        self.catalog = Catalog(jobs)
        self.inter = simulate_interactions(self.rng, self.catalog, n_train_users)
        cat = self.catalog
        rules, clusters = SkillRules(cat), JobClusters(cat)
        self.models = {
            "popularity": PopularityRecommender(cat, self.inter),
            "content-cosine": ContentRecommender(cat, "cosine"),
            "content-euclidean": ContentRecommender(cat, "euclidean"),
            "content-manhattan": ContentRecommender(cat, "manhattan"),
            "coverage": CoverageRecommender(cat),
            "knowledge-based": KnowledgeBasedRecommender(cat),
            "apriori": AprioriRecommender(cat, rules),
            "cluster": ClusterRecommender(cat, clusters),
            "item-cf": ItemCF(cat, self.inter),
            "user-cf": UserCF(cat, self.inter),
            "svd": SVDRecommender(cat, self.inter),
            "hybrid (prior weights)": HybridRecommender(cat, interactions=self.inter),
        }
        self.rules, self.clusters = rules, clusters
        self.train = [self.new_case() for _ in range(n_personas // 2)]
        self.test = [self.new_case() for _ in range(n_personas)]

    def new_case(self, **cv_kw) -> dict:
        p = make_persona(self.rng)
        rel = relevance(p, self.catalog.jobs)
        liked_pool = np.flatnonzero(rel >= 2)
        liked = [self.catalog.ids[i] for i in self.rng.choice(liked_pool, size=min(3, len(liked_pool)), replace=False)] if len(liked_pool) else []
        if liked and self.rng.random() < 0.5:
            liked[0] = self.catalog.ids[int(self.rng.integers(len(self.catalog)))]
        return {"persona": p, "rel": rel, "cv": write_cv(p, self.rng, **cv_kw), "level": observed_level(p, self.rng), "liked": liked}

    @staticmethod
    def profile_of(case: dict, scenario: str) -> UserProfile:
        if scenario == "no-info":
            return UserProfile(level=case["level"])
        prof = UserProfile.from_cv(case["cv"], level=case["level"])
        if scenario == "cv+saves":
            prof.liked = list(case["liked"])
        return prof

    def evaluate(self, model, cases, scenario: str) -> dict[str, np.ndarray]:
        out: dict[str, list] = {m: [] for m in ("ndcg", "precision", "recall", "map", "hit", "level_ok")}
        lists = []
        for c in cases:
            prof = self.profile_of(c, scenario)
            excl = {self.catalog.index[j] for j in prof.liked if j in self.catalog.index}
            order = rank(model, prof, self.catalog, excl)
            m = ranking_metrics(order, c["rel"], excl)
            top = [i for i in order if i not in excl][:K]
            lists.append(top)
            for key in m:
                out[key].append(m[key])
            li = LEVEL_NAMES.index(c["persona"].level)
            out["level_ok"].append(np.mean([abs(self.catalog.level[i] - li) <= 1 for i in top]))
        res = {k: np.array(v) for k, v in out.items()}
        flat = [i for l in lists for i in l]
        res["_coverage"] = len(set(flat)) / len(self.catalog)
        X = self.catalog.X
        div = []
        for l in lists:
            S = (X[l] @ X[l].T).toarray()
            div.append(1 - (S.sum() - len(l)) / max(1, len(l) * (len(l) - 1)))
        res["_diversity"] = float(np.mean(div))
        return res

    def add_tuned(self, weights: dict) -> None:
        cat = self.catalog
        self.models["hybrid (tuned)"] = HybridRecommender(cat, weights=weights, interactions=self.inter)
        self.models["hybrid (tuned + MMR 0.3)"] = HybridRecommender(cat, weights=weights, interactions=self.inter, diversity=0.3)

    def compare(self, a: str, b: str, scenario: str) -> dict:
        ra = self.evaluate(self.models[a], self.test, scenario)["ndcg"]
        rb = self.evaluate(self.models[b], self.test, scenario)["ndcg"]
        return paired_diff(ra, rb, seed=self.seed)

    def main_table(self) -> dict:
        table = {}
        for scen in ("no-info", "cv", "cv+saves"):
            table[scen] = {}
            for name, model in self.models.items():
                if not applicable("hybrid" if name.startswith("hybrid") else name, scen):
                    continue
                r = self.evaluate(model, self.test, scen)
                table[scen][name] = {m: bootstrap_ci(r[m], seed=self.seed) for m in ("ndcg", "precision", "recall", "map", "hit", "level_ok")}
                table[scen][name]["coverage"] = r["_coverage"]
                table[scen][name]["diversity"] = r["_diversity"]
                table[scen][name]["_ndcg_raw"] = r["ndcg"].tolist()
        return table

    def _component_cache(self, cases, scenario):
        hy = self.models["hybrid (prior weights)"]
        out = []
        for c in cases:
            prof = self.profile_of(c, scenario)
            excl = {self.catalog.index[j] for j in prof.liked if j in self.catalog.index}
            out.append((hy.components(prof), c["rel"], excl))
        return out

    @staticmethod
    def _ndcg_of(weights, cache) -> float:
        vals = []
        for comp, rel, excl in cache:
            s, _ = blend(comp, weights)
            order = np.argsort(-s, kind="stable")
            vals.append(ranking_metrics(order, rel, excl)["ndcg"])
        return float(np.mean(vals))

    def tune_weights(self, n_candidates: int = 150) -> dict:
        cache = self._component_cache(self.train[::2], "cv") + self._component_cache(self.train[1::2], "cv+saves")
        keys = list(DEFAULT_WEIGHTS)
        rng = np.random.default_rng(self.seed + 1)
        best_w, best = dict(DEFAULT_WEIGHTS), self._ndcg_of(DEFAULT_WEIGHTS, cache)
        default_train = best
        for _ in range(n_candidates):
            w = dict(zip(keys, rng.dirichlet(np.ones(len(keys)) * 0.7)))
            v = self._ndcg_of(w, cache)
            if v > best:
                best, best_w = v, w
        return {"weights": {k: round(float(v), 3) for k, v in best_w.items()}, "train_ndcg": best, "default_train_ndcg": default_train}

    def ablation(self, weights: dict) -> dict:
        res = {}
        cache = self._component_cache(self.test[::2], "cv") + self._component_cache(self.test[1::2], "cv+saves")
        res["full"] = self._ndcg_of(weights, cache)
        for k in weights:
            res[f"without {k}"] = self._ndcg_of({a: (0.0 if a == k else b) for a, b in weights.items()}, cache)
        for k in weights:
            res[f"only {k}"] = self._ndcg_of({a: (1.0 if a == k else 0.0) for a in weights}, cache)
        return res

    def noise_sweep(self, levels=(0.0, 0.15, 0.3, 0.5, 0.7), n: int = 150) -> dict:
        names = ("popularity", "content-cosine", "coverage", "knowledge-based", "apriori", "hybrid (prior weights)", "hybrid (tuned)")
        out = {}
        for lv in levels:
            cases = [self.new_case(drop=lv, junk=lv) for _ in range(n)]
            out[lv] = {nm: float(self.evaluate(self.models[nm], cases, "cv")["ndcg"].mean()) for nm in names}
        return out

    def sparsity_sweep(self, sizes=(1, 2, 4, 6, None), n: int = 150) -> dict:
        names = ("content-cosine", "coverage", "knowledge-based", "apriori", "hybrid (prior weights)", "hybrid (tuned)")
        out = {}
        for sz in sizes:
            cases = [self.new_case(drop=0.0, junk=0.0, max_skills=sz) for _ in range(n)]
            out["all" if sz is None else sz] = {nm: float(self.evaluate(self.models[nm], cases, "cv")["ndcg"].mean()) for nm in names}
        return out

    def closed_loop(self, weights: dict, sigmas=(5, 15, 25, 40), n: int = 200, topic_counts=(3, 10)) -> dict:
        hy = HybridRecommender(self.catalog, weights=weights, interactions=self.inter)
        cases = [self.new_case(drop=0.3, junk=0.3) for _ in range(n)]
        rng = np.random.default_rng(self.seed + 2)
        profiles = [self.profile_of(c, "cv") for c in cases]
        top1 = [self.catalog.jobs[rank(hy, p, self.catalog, set())[0]] for p in profiles]

        def ndcg(prof, c):
            return ranking_metrics(rank(hy, prof, self.catalog, set()), c["rel"], set())["ndcg"]

        def topics_for(policy, prof, job, nt):
            if policy == "targeted":
                return interview_plan(prof, job, nt)
            declared = sorted(prof.declared, key=lambda t: -prof.declared[t])[: min(3, nt)]
            rest = [t for t in TECH_TOPICS if t not in declared]
            return declared + [str(t) for t in rng.choice(rest, size=nt - len(declared), replace=False)]

        def after_scores(policy, sigma, nt):
            return [ndcg(prof.apply_report(simulate_interview(c["persona"], rng, sigma, topics_for(policy, prof, job, nt))), c)
                    for c, prof, job in zip(cases, profiles, top1)]

        before = [ndcg(p, c) for p, c in zip(profiles, cases)]
        out = {"before": float(np.mean(before))}
        for policy in ("targeted", "untargeted"):
            for sg in sigmas:
                a = after_scores(policy, sg, 6)
                out[f"{policy}_sigma_{sg}"] = {"after": float(np.mean(a)), **paired_diff(a, before, seed=self.seed)}
            for nt in topic_counts:
                a = after_scores(policy, 15, nt)
                out[f"{policy}_topics_{nt}"] = {"after": float(np.mean(a)), **paired_diff(a, before, seed=self.seed)}
        return out

    def skill_completion(self, n: int = 300, hold_frac: float = 0.34, k: int = 5) -> dict:
        from collections import Counter
        df = Counter(sk for j in self.catalog.jobs for sk in j.skills)
        common = [sk for sk, _ in df.most_common()]
        rng = np.random.default_rng(self.seed + 3)
        res = {"apriori": {"hit": [], "recall": []}, "popular-skills": {"hit": [], "recall": []}}
        for _ in range(n):
            c = self.new_case(drop=0.0, junk=0.0)
            skills = sorted(extract_skills(c["cv"]))
            if len(skills) < 5:
                continue
            hide = set(rng.choice(skills, size=max(1, int(len(skills) * hold_frac)), replace=False))
            shown = set(skills) - hide
            sug = {"apriori": [s for s, _ in self.rules.next_skills(shown, k)],
                   "popular-skills": [s for s in common if s not in shown][:k]}
            for name, lst in sug.items():
                got = len(hide & set(lst))
                res[name]["hit"].append(float(got > 0))
                res[name]["recall"].append(got / len(hide))
        return {name: {m: bootstrap_ci(v, seed=self.seed) for m, v in d.items()} | {"n": len(d["hit"])} for name, d in res.items()}
