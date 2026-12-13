import numpy as np
import pandas as pd
import pytest

from masaar.engine import interview
from masaar.engine.adaptive import FOCUS_BONUS, candidate_logits, choose_next
from masaar.engine.providers import BankProvider
from masaar.engine.report import build_report
from masaar.question_bank import BY_ID, candidates
from masaar.recsys import (Catalog, ContentRecommender, CoverageRecommender, HybridRecommender, Interactions, ItemCF,
                           JobClusters, KnowledgeBasedRecommender, PopularityRecommender, SkillRules, SVDRecommender, UserCF,
                           UserProfile, apriori, association_rules, extract_skills, load_jobs_csv, seed_jobs, topic_strength)
from masaar.recsys.base import level_fit, requirement_fit
from masaar.recsys.data import ROLE_PROFILE, build_job, detect_columns
from masaar.recsys.evaluate import (Bench, bootstrap_ci, make_persona, paired_diff, ranking_metrics, relevance, simulate_interview,
                                    write_cv)
from masaar.recsys.loop import interview_plan, run_iteration, skill_gap, what_if
from masaar.recsys.models import mmr_order


@pytest.fixture(scope="module")
def jobs():
    return seed_jobs()


@pytest.fixture(scope="module")
def cat(jobs):
    return Catalog(jobs)


ANALYST = "Python, pandas, SQL joins, built Power BI dashboards, A/B testing and statistics"


def test_extractor_finds_skills_and_ignores_boilerplate():
    found = extract_skills("We use PostgreSQL and Tableau; you know Python and scikit-learn.")
    assert set(found) == {"PostgreSQL", "Tableau", "Scikit-learn"}
    assert extract_skills("Join our team! You must react quickly and we offer a great culture.") == {}


def test_keyword_stuffing_is_capped():
    once, stuffed = topic_strength(extract_skills("sql")), topic_strength(extract_skills("sql " * 50))
    assert stuffed["sql"] <= 0.64 and stuffed["sql"] > once["sql"]


def test_seed_catalogue_is_labelled_reproducible_and_derived(jobs):
    assert len(jobs) == 128 and {j.source for j in jobs} == {"synthetic-seed"}
    assert [j.id for j in seed_jobs()] == [j.id for j in jobs] and seed_jobs(seed=8)[0].description != jobs[0].description
    for role, prof in ROLE_PROFILE.items():
        mine = [j for j in jobs if j.role == role]
        assert mine and all(all(t in j.requirements for t in prof["core"]) for j in mine)
    assert all(j.requirements and j.skills for j in jobs)


def test_csv_loader_detects_columns_and_builds_jobs(tmp_path):
    df = pd.DataFrame({"Job Title": ["Senior Data Analyst", "Chef"], "Job Description": ["SQL, Tableau, statistics and A/B testing.", "Cook food."],
                       "Company Name": ["Acme", "Diner"], "Location": ["Cairo", "Giza"]})
    path = tmp_path / "jobs.csv"
    df.to_csv(path, index=False)
    assert detect_columns(list(df.columns))["title"] == "Job Title"
    loaded = load_jobs_csv(path)
    assert len(loaded) == 1 and loaded[0].level == "Senior" and loaded[0].role == "Data Analyst"


def test_profile_blends_claim_and_evidence_and_never_mutates():
    p = UserProfile.from_cv(ANALYST)
    base = p.proficiency()["sql"]
    rep = {"topic_scores": {"sql": 20.0, "behavioral": 90.0}, "per_question": [{"topic": "sql"}, {"topic": "sql"}]}
    q = p.apply_report(rep)
    assert p.evidence == {} and "sql" in q.evidence and "behavioral" not in q.evidence
    assert q.proficiency()["sql"] < base
    w = min(0.85, 0.5 + 0.1 * 2)
    assert q.proficiency()["sql"] == pytest.approx((1 - w) * base + w * 0.2, abs=1e-3)


def test_profile_credits_proven_but_unclaimed_skills_and_averages_across_interviews():
    p = UserProfile.from_cv("Python only")
    rep = {"topic_scores": {"statistics": 90.0}, "per_question": [{"topic": "statistics"}]}
    q = p.apply_report(rep)
    assert q.proficiency()["statistics"] == pytest.approx(0.81)
    q2 = q.apply_report({"topic_scores": {"statistics": 30.0}, "per_question": [{"topic": "statistics"}]})
    assert q2.evidence["statistics"] == {"score": 60.0, "n": 2}


def test_profile_json_round_trip():
    p = UserProfile.from_cv(ANALYST, level="Mid-level").apply_report({"topic_scores": {"sql": 70.0}, "per_question": [{"topic": "sql"}]})
    assert UserProfile.from_dict(p.to_dict()).proficiency() == p.proficiency()
    assert UserProfile().is_cold and not p.is_cold


def test_requirement_fit_is_monotone_and_bounded(jobs):
    job = jobs[0]
    full = {t: 1.0 for t in job.requirements}
    assert requirement_fit(job, full)[0] == pytest.approx(1.0) and requirement_fit(job, {})[0] == 0.0
    prof = {}
    last = 0.0
    for t in job.requirements:
        prof[t] = 0.7
        cov = requirement_fit(job, prof)[0]
        assert cov >= last
        last = cov


def test_level_fit_prefers_same_level_then_below_then_above():
    assert level_fit(1, 1) > level_fit(1, 0) > level_fit(1, 2) > level_fit(1, 3) >= 0


def test_apriori_matches_mlxtend_on_random_baskets_and_on_the_catalogue(jobs):
    mlx = pytest.importorskip("mlxtend.frequent_patterns")
    from mlxtend.preprocessing import TransactionEncoder
    rng = np.random.default_rng(0)
    items = list("abcdefgh")
    for tx in ([set(rng.choice(items, size=int(rng.integers(1, 6)), replace=False)) for _ in range(60)], [set(j.skills) for j in jobs]):
        te = TransactionEncoder()
        df = pd.DataFrame(te.fit(tx).transform(tx), columns=te.columns_)
        ref = mlx.apriori(df, min_support=0.1, use_colnames=True, max_len=3)
        ref = {frozenset(s): v for s, v in zip(ref["itemsets"], ref["support"])}
        mine = apriori(tx, min_support=0.1, max_len=3)
        assert set(mine) == set(ref) and all(mine[k] == pytest.approx(ref[k]) for k in ref)


def test_association_rule_numbers_on_a_hand_example():
    tx = [{"a", "b"}, {"a", "b"}, {"a", "b", "c"}, {"a", "c"}, {"b"}]
    freq = apriori(tx, min_support=0.2, max_len=2)
    rules = association_rules(freq, min_confidence=0.0)
    r = rules[(rules.antecedent == frozenset({"a"})) & (rules.consequent == "b")].iloc[0]
    assert r.support == pytest.approx(3 / 5) and r.confidence == pytest.approx(3 / 4) and r.lift == pytest.approx((3 / 4) / (4 / 5))


def test_skill_rules_infer_only_missing_skills(cat):
    rules = SkillRules(cat)
    have = {"RAG"}
    inferred = rules.infer(have)
    assert "RAG" not in inferred and inferred.get("Prompt engineering", 0) > 0.9
    assert rules.next_skills(have, 3)[0][1] >= rules.next_skills(have, 3)[-1][1]


def test_recommend_order_matches_scores_and_respects_exclusions(cat):
    p = UserProfile.from_cv(ANALYST, level="Junior")
    for model in (ContentRecommender(cat), CoverageRecommender(cat), KnowledgeBasedRecommender(cat), HybridRecommender(cat)):
        s = model.scores(p)
        assert s.shape == (len(cat),) and np.isfinite(s).all()
        recs = model.recommend(p, k=5)
        assert [r.job.id for r in recs] == [cat.ids[i] for i in np.argsort(-s, kind="stable")[:5]]
        banned = {recs[0].job.id}
        assert recs[0].job.id not in {r.job.id for r in model.recommend(p, k=5, exclude=banned)}


def test_analyst_cv_gets_analyst_jobs(cat):
    top = HybridRecommender(cat).recommend(UserProfile.from_cv(ANALYST, level="Junior"), k=5)
    assert sum(r.job.role in ("Data Analyst", "Business Analyst", "Data Scientist") for r in top) >= 4


def test_euclidean_ranks_like_cosine_on_normalised_tfidf(cat):
    p = UserProfile.from_cv(ANALYST)
    cos = np.argsort(-ContentRecommender(cat, "cosine").scores(p), kind="stable")[:20]
    euc = np.argsort(-ContentRecommender(cat, "euclidean").scores(p), kind="stable")[:20]
    assert list(cos) == list(euc)


def test_knowledge_based_constraints_sink_violations(cat):
    p = UserProfile.from_cv(ANALYST, level="Beginner", target_role="Data Analyst", locations=["Cairo"])
    kb = KnowledgeBasedRecommender(cat)
    ok = kb.constraints_ok(p)
    s = kb.scores(p)
    assert ok.any() and (~ok).any() and s[ok].min() > s[~ok].max()
    n_ok = int(ok.sum())
    top = kb.recommend(p, k=n_ok + 2)
    assert all(r.job.role == "Data Analyst" and r.job.level_index <= 1 and (r.job.remote or r.job.location == "Cairo") for r in top[:n_ok])
    assert not any(r.job.role == "Data Analyst" and r.job.level_index <= 1 and (r.job.remote or r.job.location == "Cairo") for r in top[n_ok:])


def test_cold_start_uses_popularity_and_level_only(cat):
    h = HybridRecommender(cat)
    recs = h.recommend(UserProfile(level="Junior"), k=5)
    assert set(recs[0].parts) == {"popularity", "level"}
    assert sum(r.job.level_index in (0, 1, 2) for r in recs) == 5


def test_hybrid_parts_sum_to_score_and_explanations_are_complete(cat):
    p = UserProfile.from_cv(ANALYST, level="Junior").apply_report({"topic_scores": {"sql": 85.0}, "per_question": [{"topic": "sql"}]})
    for r in HybridRecommender(cat).recommend(p, k=5):
        assert sum(r.parts.values()) == pytest.approx(r.score, abs=1e-9)
        assert len(r.reasons) >= 2 and any("Level" in x or "stretch" in x or "Below" in x for x in r.reasons)
    assert any("interview" in x for r in HybridRecommender(cat).recommend(p, k=10) for x in r.reasons)


def test_mmr_with_exclusions_keeps_relevance(cat):
    p = UserProfile.from_cv(ANALYST, level="Junior")
    plain, diverse = HybridRecommender(cat), HybridRecommender(cat, diversity=0.3)
    ex = {plain.recommend(p, 1)[0].job.id}
    a, b = plain.recommend(p, 10, exclude=ex), diverse.recommend(p, 10, exclude=ex)
    assert a[0].job.id == b[0].job.id and not ex & {r.job.id for r in b}
    assert len({r.job.id for r in a} & {r.job.id for r in b}) >= 6
    lam1 = mmr_order(np.arange(len(cat), dtype=float), cat.X, 5, 1.0)
    assert lam1 == list(np.argsort(-np.arange(len(cat), dtype=float))[:5])


def test_collaborative_models_need_saves_and_use_them(cat):
    rng = np.random.default_rng(0)
    inter = Interactions()
    for u in range(40):
        pool = [j.id for j in cat.jobs if j.role == ("Data Analyst" if u % 2 else "Backend Developer")]
        for jid in rng.choice(pool, 4, replace=False):
            inter.add(f"u{u}", str(jid))
    pool = [j.id for j in cat.jobs if j.role == "Data Analyst"]
    fan = UserProfile(liked=pool[:2])
    for model in (ItemCF(cat, inter), UserCF(cat, inter), SVDRecommender(cat, inter)):
        assert not model.scores(UserProfile()).any()
        top = model.recommend(fan, k=5, exclude=set(fan.liked))
        assert sum(r.job.role == "Data Analyst" for r in top) >= 4, model.name
    assert PopularityRecommender(cat, inter).scores(fan).max() > 0


def test_clusters_recover_role_families(cat):
    jc = JobClusters(cat, k=8)
    assert jc.purity_vs_roles()["purity"] > 0.7 and all(jc.describe(c) for c in range(8))


def test_ranking_metrics_hand_checked():
    rel = np.array([3, 0, 2, 0, 1, 0])
    best = ranking_metrics([0, 2, 4, 1, 3, 5], rel, set(), k=3)
    assert best["ndcg"] == pytest.approx(1.0) and best["precision"] == pytest.approx(2 / 3) and best["recall"] == 1.0 and best["hit"] == 1.0
    worst = ranking_metrics([1, 3, 5], rel, set(), k=3)
    assert worst["ndcg"] == 0.0 and worst["hit"] == 0.0
    swapped = ranking_metrics([2, 0, 4], rel, set(), k=3)
    assert 0 < swapped["ndcg"] < 1
    assert ranking_metrics([0, 2, 4], rel, {0}, k=2)["precision"] == 0.5


def test_bootstrap_helpers():
    x = np.random.default_rng(0).normal(0.5, 0.1, 200)
    m, lo, hi = bootstrap_ci(x)
    assert lo < m < hi and hi - lo < 0.05
    d = paired_diff(x + 0.1, x)
    assert d["lo"] > 0 and d["p_not_better"] == 0.0


def test_simulator_is_consistent():
    rng = np.random.default_rng(1)
    p = make_persona(rng, roles=["Data Analyst"])
    assert p.role == "Data Analyst" and all(0 <= v <= 1 for v in p.skills.values())
    cv = write_cv(p, rng, drop=0.0, junk=0.0)
    assert set(topic for topic in topic_strength(extract_skills(cv))) <= {t for t, v in p.skills.items() if v > 0.15}
    rel = relevance(p, seed_jobs())
    assert rel.max() == 3 and (rel >= 2).sum() > 3
    rep = simulate_interview(p, rng, 0.0, ["sql"])
    assert rep["topic_scores"]["sql"] == pytest.approx(100 * p.skills["sql"])


def test_benchmark_runs_end_to_end_and_hybrid_beats_popularity(jobs):
    b = Bench(jobs, n_personas=30, n_train_users=80, seed=3)
    tuned = b.tune_weights(n_candidates=10)
    b.add_tuned(tuned["weights"])
    table = b.main_table()
    assert "content-cosine" not in table["no-info"] and "item-cf" not in table["cv"] and "item-cf" in table["cv+saves"]
    for scen in ("cv", "cv+saves"):
        assert table[scen]["hybrid (tuned)"]["ndcg"][0] > table[scen]["popularity"]["ndcg"][0] + 0.2
    assert tuned["train_ndcg"] >= tuned["default_train_ndcg"]


def test_interview_plan_prefers_important_unknown_topics(cat):
    job = next(j for j in cat.jobs if j.role == "Data Scientist")
    plan = interview_plan(UserProfile(), job, n=4)
    assert plan[0] == max(job.requirements, key=job.requirements.get) and set(plan) <= set(job.requirements)
    known = UserProfile(evidence={plan[0]: {"score": 80.0, "n": 3}})
    assert interview_plan(known, job, n=4)[0] != plan[0]
    padded = interview_plan(UserProfile(declared={"mlops": 0.9}), job, n=len(job.requirements) + 1)
    assert "mlops" in padded


def test_run_iteration_shows_movement_and_leaves_input_alone(cat):
    h = HybridRecommender(cat)
    p = UserProfile.from_cv("Python, SQL", level="Junior")
    snap = p.to_dict()
    chosen = h.recommend(p, 1)[0].job
    res = run_iteration(h, p, {"topic_scores": {t: 95.0 for t in chosen.requirements}, "per_question": [{"topic": t} for t in chosen.requirements]}, chosen.id)
    assert p.to_dict() == snap and res.profile_after.evidence
    assert res.chosen_fit_after > res.chosen_fit_before and res.topic_changes
    assert all(m.before != m.after for m in res.movements)
    weak = run_iteration(h, p, {"topic_scores": {t: 5.0 for t in chosen.requirements}, "per_question": [{"topic": t} for t in chosen.requirements]}, chosen.id)
    assert weak.chosen_fit_after < res.chosen_fit_after


def test_skill_gap_and_what_if_agree(cat):
    h = HybridRecommender(cat)
    p = UserProfile.from_cv("Python, pandas", level="Junior")
    recs = h.recommend(p, 10)
    gaps = skill_gap(recs, p)
    assert gaps and gaps == sorted(gaps, key=lambda g: -g["weight"])
    w = what_if(h, p, gaps[0]["topic"], 0.8)
    assert w["coverage_after"] > w["coverage_before"]


def test_focus_topics_default_is_a_no_op_and_bonus_is_applied():
    cands = candidates("Data Analyst", "Technical")
    base = candidate_logits(cands, "Medium", set(), None, None)
    assert np.allclose(base, candidate_logits(cands, "Medium", set(), None, None, ()))
    topic = cands[0].topic
    boosted = candidate_logits(cands, "Medium", set(), None, None, {topic})
    for q, a, b in zip(cands, base, boosted):
        assert float(b - a) == pytest.approx(FOCUS_BONUS if q.topic == topic else 0.0)
    covered = candidate_logits(cands, "Medium", {topic}, None, None, {topic})
    assert np.allclose(covered, candidate_logits(cands, "Medium", {topic}, None, None, ()))


def test_selected_job_steers_the_interview_and_the_report_flows_back(toolkit, cat):
    h = HybridRecommender(cat)
    profile = UserProfile.from_cv("Python, SQL, Excel", level="Junior")
    job = next(r.job for r in h.recommend(profile, 10) if r.job.role == "Data Analyst")
    bank_topics = {q.topic for q in candidates("Data Analyst", "Technical")}
    focus = [t for t in interview_plan(profile, job, 6) if t in bank_topics]
    assert focus
    cfg = dict(candidate="T", role="Data Analyst", level="Junior", kind="Technical", difficulty_mode="Adaptive", total=3, seed=5,
               decoding={"temperature": 0.0, "top_k": 0, "top_p": 1.0, "votes": 1}, focus_topics=focus)
    state = interview.start(dict(cfg), BankProvider(), toolkit)
    assert state["question"]["topic"] in focus
    while state["status"] == "active":
        interview.submit(state, BY_ID[state["question"]["id"].split("~")[0]].reference, "typing", BankProvider(), toolkit)
    report = build_report(state)
    after = profile.apply_report(report)
    assert after.evidence and set(after.evidence) <= set(report["topic_scores"]) and after.proficiency() != profile.proficiency()
