# Career recommender — design, data, evaluation, limits

The Recommender Systems half of the platform. It ranks jobs for a skill profile, explains each ranking, and shares one skill vocabulary with the interviewer so that **an interview changes the recommendations and a chosen job steers the interview**.

```
 CV text ──► skill extractor ──┐
                               ├──► UserProfile ──► recommenders ──► ranked jobs + reasons ──► user picks a job
 interview report ─────────────┘        ▲                                                            │
 (topic_scores per answer)              │                                                            ▼
                                        └──── apply_report ◄──── report ◄──── interview on THAT job (focus_topics)
```

The shared vocabulary is the 16 `TOPICS` of the question bank (SQL, statistics, ML, LLM, backend, …). A CV skill, a job requirement and an interview score all land on the same topic, which is what makes the loop possible.

## Files

| File | What it does |
|---|---|
| `recsys/skills.py` | 82-skill lexicon over the 14 technical topics; `extract_skills`; `topic_strength` (diminishing returns, repeated words capped) |
| `recsys/data.py` | `Job`; `load_jobs_csv` (column auto-detect, level and role inferred from title); `catalog_stats` |
| `recsys/seed_jobs.py` | Development catalogue: 128 **synthetic** postings, every one marked `source="synthetic-seed"` |
| `recsys/profile.py` | `UserProfile`: CV claims + interview evidence → one proficiency per topic; `apply_report` |
| `recsys/base.py` | `Catalog` (TF-IDF space), `requirement_fit`, `level_fit`, explanations |
| `recsys/models.py` | The recommenders (table below) |
| `recsys/loop.py` | `interview_plan`, `run_iteration`, `skill_gap`, `what_if` |
| `recsys/evaluate.py` | Persona simulator, metrics, benchmark, ablation, noise/sparsity sweeps, closed-loop experiment, weight tuning |
| `career_ui.py` | The Career Hub page (layout only) |

## Course techniques and where they are used

| Course material | Implemented as | Used for |
|---|---|---|
| Sec 2 popularity | `PopularityRecommender` | baseline; cold-start fallback |
| Sec 3 memory-based CF (cosine) | `ItemCF`, `UserCF` (matrix built correctly: duplicates count once, norms guarded) | needs saved-job interactions |
| Ch 5 matrix factorisation | `SVDRecommender` (truncated SVD, new users folded in) | same |
| Sec 4 knowledge-based (constraints) | `KnowledgeBasedRecommender.constraints_ok` | level / place / role filters |
| Sec 4 case-based (weighted normalised distance, `explain_item`) | `KnowledgeBasedRecommender.scores`, `base.explain` | ranking and the "why" card |
| Sec 5 Apriori / association rules | `apriori`, `association_rules`, `SkillRules`, `AprioriRecommender` (written from scratch, tested against mlxtend) | "skills employers bundle together", next-skill suggestions |
| Sec 7 content-based (TF-IDF, cosine / euclidean / manhattan) | `ContentRecommender` | CV text vs posting text |
| Ch 7 clustering | `JobClusters`, `ClusterRecommender` (k-means, k by silhouette) | job families |
| Ch 6 hybrid | `HybridRecommender` (weighted blend, cold-start switch, MMR) | the Career Hub default |

Not implemented: neural collaborative filtering (ch 9) and the classification-based buy-propensity model of Sec 5 — neither fits job recommendation without real interaction data, and adding them would be decoration. Say so if asked.

## Data — read this before the discussion

- **The bundled catalogue is synthetic.** Companies are invented and descriptions are assembled from phrase templates. The generator writes only text; requirements are then *derived* by the same extractor used for real data, so the pipeline is the real one.
- **Real data:** download any job-postings CSV (for example a Kaggle "job postings" dataset) on your own machine and either upload it in the Career Hub, or run the benchmark on it: `python -m masaar.recsys.evaluate --jobs path/to/postings.csv --write-weights`. It needs a title and a description column; the others are optional. This workspace could not reach Kaggle, so **no real postings were used in any number below**.
- Level and role of real postings are inferred from the title with keyword rules; check `catalog_stats` for how many postings were dropped for having no recognised skill.

## How the models are evaluated, and what that does and does not show

There is no real user data, so users are **simulated personas**: a hidden true skill vector from a role family and level; the system sees only a noisy CV written from it (true skills forgotten, junk skills added). Ground truth is graded relevance from **role family + level only** (3 same role, 2 adjacent role per an adjacency table we wrote, minus 1 for one level away, 0 for two or more). Models never see the persona's role. Metrics: NDCG@10, Precision, Recall, MAP, HitRate, level-appropriateness, catalogue coverage, list diversity; 95 % bootstrap intervals over 300 personas; paired bootstrap for differences. Collaborative models are trained on 400 simulated users' saved jobs. Hybrid weights are tuned on 150 separate personas and tested on the 300.

What this shows: how methods compare, how they degrade with a bad or short CV, whether each component earns its place. What it does not show: accuracy on real people or real postings. The synthetic catalogue was built from the same role profiles as the personas, so absolute scores are optimistic. Rerun on a real CSV before quoting any number as a result about the real world.

### Results (synthetic catalogue, simulated personas, seed 0; full tables in `docs/RECSYS_RESULTS.md`)

NDCG@10, user pasted a CV:

| popularity | content (cosine) | content (manhattan) | skill coverage | association rules | job families | knowledge-based | **hybrid, prior weights** | **hybrid, tuned** |
|---|---|---|---|---|---|---|---|---|
| 0.200 | 0.431 | 0.314 | 0.537 | 0.460 | 0.555 | 0.699 | 0.715 | 0.859 |

- Every personalised method beats popularity by a wide margin once a CV exists. With **no information at all** nothing does much (best 0.231 against 0.200): a cold-start user cannot be served well, and the product says so instead of pretending.
- **The hybrid with our prior weights is not clearly better than the knowledge-based model alone** (difference +0.016, 95 % CI [−0.003, +0.034] with a CV; +0.029 [+0.010, +0.046] with saved jobs). The prior was a guess, and the benchmark shows it.
- Tuning on separate personas lifts held-out NDCG from 0.721 to 0.866 (paired difference +0.144 CI [+0.128, +0.160] with a CV). **But the tuned weights give skill coverage almost no weight (0.002)**, because on this simulator the job-family and level signals already identify the role. Do not present those weights as general truth: on a real catalogue, rerun with `--write-weights`; the app loads whatever `artifacts/recsys_weights.json` holds. Coverage still drives the explanations and the skill-gap analysis, which do not depend on the blend weights.
- Ablation (tuned weights): removing the level signal costs 0.25 NDCG and removing job families costs 0.13; removing content-based text similarity *improves* the blend slightly (+0.009), i.e. TF-IDF on a noisy CV is the weakest signal here.
- Euclidean ranks exactly like cosine on L2-normalised TF-IDF (identical rows in the table, by mathematics, not by accident); Manhattan is worse.
- Collaborative filtering (item-CF 0.610, SVD 0.560, user-CF 0.527 with three saved jobs) helps only when saves exist and is below the skill-based methods on simulated users; it adds a little inside the hybrid (+0.012 when included).
- Robustness: with half of the true skills dropped and as many junk skills added, tuned-hybrid NDCG falls from 0.871 to 0.725; at 70 % it is 0.497. With a one-skill CV it is 0.520.
- MMR re-ranking (variety 0.3) trades accuracy for diversity: NDCG 0.859 → 0.824 with a CV, list diversity 0.72 → 0.75.
- Next-skill suggestions from association rules: Hit@5 0.44 [0.39, 0.50] against 0.33 [0.28, 0.39] for "the most common skills you have not listed"; the intervals overlap slightly, so call this a modest gain.
- Job families found by k-means (k = 8 by silhouette) match the role labels with purity 0.883 and adjusted Rand index 0.796; high because the roles generate the text in the synthetic catalogue.

### The closed loop: does an interview improve the recommendations?

Same persona and recommender before and after one simulated interview folded into the profile. The interview asks the topics of the top recommended job (`interview_plan`). Interview scores are simulated as 100 × true proficiency + noise with standard deviation σ, so this measures *how much an interview of a given accuracy could help*, not how accurate MASAAR's grader is (that is what `masaar/grader_eval.py` is for).

| Weak CV, tuned hybrid | NDCG@10 before | after | change | 95 % CI |
|---|---|---|---|---|
| σ = 5, 6 topics | 0.842 | 0.872 | +0.030 | [+0.021, +0.040] |
| σ = 15, 6 topics | 0.842 | 0.865 | +0.023 | [+0.014, +0.031] |
| σ = 40, 6 topics | 0.842 | 0.855 | +0.013 | [+0.000, +0.026] |
| σ = 15, 10 topics | 0.842 | 0.873 | +0.031 | [+0.021, +0.042] |

With the prior weights the gains are +0.016 to +0.045. **The effect is real but small**: an interview improves the ranking a little, more when it covers more topics and when its scores are accurate, and a very noisy interview (σ = 40) barely helps. Its larger value is in the explanations, the skill-gap list and the study plan, not in re-sorting ten jobs. A generic interview that ignores the chosen job helps less: with tuned weights at σ = 40 it gives −0.005 [−0.017, +0.006], i.e. no detectable gain, while the job-focused one gives +0.013.

## Known limits

- No real users, no real postings in any reported number (see Data).
- The skill lexicon has 82 skills; postings that use other words are under-read. Check recognised-skill counts on real data.
- Level and role of real postings are guessed from titles.
- One user per demo session, so collaborative filtering cannot be shown live; it is evaluated offline on simulated users.
- The adjacency table behind the ground truth is our judgement. Review it.
- Weights tuned on synthetic data should be re-tuned on real data.
- A persona's ground truth depends on role and level, not on the user's actual career goals.

## Run it

```bash
streamlit run app.py                                              # opens on the Career Hub
python -m masaar.recsys.evaluate                                  # benchmark -> docs/RECSYS_RESULTS.md, artifacts/recsys_benchmark.json (~45 s)
python -m masaar.recsys.evaluate --jobs postings.csv --write-weights   # the same on real postings, and save the tuned weights
python -m pytest -q                                               # all tests
```
