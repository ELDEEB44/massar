@st.cache_resource(show_spinner="Building the recommender…")
def _models(src: str, jobs_json: str | None):
    jobs = seed_jobs() if src == "seed" else [Job(**d) for d in json.loads(jobs_json)]
    cat = Catalog(jobs)
    hybrid = HybridRecommender(cat, weights=default_weights())
    apriori = AprioriRecommender(cat, hybrid.apriori.rules)
    return {"hybrid": hybrid, "popularity": PopularityRecommender(cat), "content": ContentRecommender(cat), "coverage": CoverageRecommender(cat),
            "kb": KnowledgeBasedRecommender(cat), "apriori": apriori, "cluster": ClusterRecommender(cat, hybrid.clusters.clusters),
            "_rules": hybrid.apriori.rules}, cat


def current_profile(ss) -> UserProfile:
    p = UserProfile.from_cv(ss.career_cv, level=ss.career_level, target_role=ss.career_role, locations=list(ss.career_where)) if ss.career_cv.strip() \
        else UserProfile(level=ss.career_level, target_role=ss.career_role, locations=list(ss.career_where))
    p.evidence = json.loads(json.dumps(ss.career_evidence))
    p.liked = list(ss.career_liked)
    return p


def _start_interview(ss, job: Job, focus: list[str], provider, toolkit, store) -> None:
    role = job.role if job.role in ROLES else (ss.get("s_role") or "Data Analyst")
    cfg = {"candidate": (ss.get("s_name") or "Candidate").strip() or "Candidate", "role": role, "level": ss.career_level, "kind": "Technical",
           "difficulty_mode": "Adaptive", "total": 6, "focus_topics": list(focus),
           "decoding": {"temperature": ss.get("s_temp", 0.7), "top_k": ss.get("s_topk", 3), "top_p": ss.get("s_topp", 0.9), "votes": ss.get("s_votes", 5)}}
    ss.iv = interview.start(cfg, provider, toolkit)
    ss.sid = store.create_session(ss.iv["config"], provider.label)
    ss.report, ss.confirm_exit, ss.career_job, ss["page"] = None, False, job.id, 0


def _apply(ss, model, profile: UserProfile, job_id: str) -> None:
    res = run_iteration(model, profile, ss.report, job_id)
    ss.career_evidence = res.profile_after.evidence
    ss.career_iter, ss.career_applied = res, ss.sid
