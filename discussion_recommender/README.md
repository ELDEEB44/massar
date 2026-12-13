# مناقشة مادة Recommender Systems: اقرأ ده الأول

الفولدر ده فيه **الأجزاء بتاعة الريكومندر بس** من المشروع الكبير، متقسمة على 6 أجزاء (جزء لكل واحد في التيم).

| الملف | فيه إيه |
|---|---|
| `README.md` | الخريطة دي: كل جزء، ملفاته، جملة الـ 30 ثانية، الأرقام اللي تتحفظ، الأوامر |
| `TEAM_SPLIT.md` | مين ياخد أنهي جزء، وإزاي تذاكروا وتتدربوا النهاردة |
| `QUESTIONS.md` | الأسئلة المتوقعة من الدكتورة وإجاباتها، جزء جزء |
| `code/` | نسخ من الكود المهم، اسم كل ملف بيبدأ برقم الجزء (`part1_...` لحد `part6_...`) |

> الملفات اللي في `code/` **نسخ للقراءة فقط**. الأصل اللي بيشتغل في `masaar/recsys/`. لو غيّرت حاجة في الأصل شغّل `python scripts/build_discussion_folders.py` والتست `tests/test_discussion_folders.py` بيقولك لو في نسخة اتأخرت عن الأصل.

## الفكرة في جملة

الـ **skill profile** بتاع المستخدم بيدخل الـ recommender، والـ recommender بيرشح وظايف، والمستخدم يختار وظيفة فيتعملّه **interview على الوظيفة دي**، ونتيجة الـ interview بترجع تعدّل الـ profile فالترشيحات تتغير. ده الـ **closed loop**، وده اللي بيربط المادتين.

```
 CV ──► skill extractor ──┐
                          ├──► UserProfile ──► recommenders ──► ranked jobs + reasons ──► user picks a job
 interview report ────────┘        ▲                                                            │
                                   └──── apply_report ◄──── report ◄──── interview on THAT job (focus_topics)
```

المفردات المشتركة هي الـ 16 `TOPICS` بتوع الـ question bank (SQL, statistics, ML, …). مهارة في الـ CV، ومتطلب في وظيفة، ودرجة في interview كلهم بيقعوا على نفس الـ topic، وده اللي بيخلّي الـ loop ممكن.

## الأجزاء الستة

| # | الجزء | الملفات في `code/` | تقنيات الكورس | جملة الـ 30 ثانية |
|---|---|---|---|---|
| 1 | الداتا والـ skills والـ profile | `part1_data_loading`, `part1_skills_lexicon`, `part1_user_profile`, `part1_synthetic_catalogue` | تمثيل الـ user والـ item، cold start | نطلّع skills من نص الـ CV والوظايف بنفس الـ extractor (82 skill في 14 topic). الـ profile بيخلط اللي المستخدم **ادّعاه** مع اللي الـ interview **أثبته**، والإثبات بيتقدّم (حتى 85%) لأن الادعاء رخيص. |
| 2 | Content-based و knowledge-based و case-based | `part2_catalog_and_fit_functions`, `part2_content_and_knowledge_based` | Sec 4 و Sec 7 | TF-IDF بين نص المستخدم ونص الوظيفة (cosine / euclidean / manhattan). الـ knowledge-based: شروط صارمة (level, مكان, role) وبعدها مسافة موزونة بين مهارات المستخدم ومتطلبات الوظيفة. وبنكتب **سبب** لكل ترشيح. |
| 3 | Association rules و clustering | `part3_apriori_association_rules`, `part3_kmeans_job_families` | Sec 5 و Ch 7 | كل وظيفة "سلة" skills. Apriori (كتبناه من الصفر وبنقارنه بـ mlxtend) بيطلّع قواعد زي "اللي بيطلب Pandas بيطلب SQL". k-means على متطلبات الوظايف بيطلّع "عائلات" وظايف (k=8 بالـ silhouette). |
| 4 | Popularity و collaborative filtering و SVD | `part4_popularity_cf_svd` | Sec 2 و Sec 3 و Ch 5 | popularity هي الـ baseline. item-CF و user-CF و SVD بيشتغلوا على الوظايف اللي المستخدمين حفظوها. محتاجين saves، فمش في الـ demo الحي وبنقيّمهم offline على مستخدمين محاكَيين. |
| 5 | الـ hybrid والـ closed loop | `part5_hybrid_and_mmr`, `part5_closed_loop`, `part5_link_to_interviewer`, `part5_link_from_career_hub` | Ch 6 | بنخلط 7 إشارات (بعد ما نرجّعها كلها لمقياس 0..1) بأوزان اتضبطت على personas منفصلة. MMR للتنوّع. بعد الـ interview: الـ profile بيتحدّث، الـ gaps بتترتّب، ونقدر نجاوب "لو اتعلمت X إيه اللي هيتغير". |
| 6 | التقييم | `part6_evaluation_benchmark` | Evaluation | مفيش مستخدمين حقيقيين، فعملنا 300 persona محاكاة: ground truth من الـ role والـ level بس، والموديلات مش بتشوفهم. المقاييس NDCG@10 وغيره مع bootstrap CI، وablation وnoise وsparsity وclosed-loop. |

## أرقام لازم تتحفظ (من الداتا الـ synthetic، seed 0، ملف `docs/RECSYS_RESULTS.md`)

NDCG@10 والمستخدم لصق CV:

| popularity | content (cosine) | content (manhattan) | coverage | apriori | clusters | knowledge-based | hybrid (prior) | hybrid (tuned) |
|---|---|---|---|---|---|---|---|---|
| 0.200 | 0.431 | 0.314 | 0.537 | 0.460 | 0.555 | 0.699 | 0.715 | 0.859 |

- من غير أي معلومة عن المستخدم (cold start) أحسن موديل 0.231 قصاد 0.200 للـ popularity. يعني **مفيش حاجة بتنفع**، والمنتج بيقول كده.
- الـ hybrid بالأوزان الأولية **مش أحسن بوضوح** من knowledge-based لوحده: فرق +0.016، الـ CI من −0.003 لـ +0.034 (بيعدّي الصفر).
- ضبط الأوزان على personas منفصلة رفع NDCG على الـ test من 0.721 لـ 0.866. بس coverage خد وزن ≈ 0.002 (الـ level والـ job family كفّوا في الـ simulator). **ماتقدّمش الأوزان دي كحقيقة عامة.**
- Ablation: شيل الـ level = −0.25، شيل الـ clusters = −0.13، شيل الـ content = **+0.009** (أضعف إشارة).
- Euclidean = cosine بالظبط (TF-IDF متعيّر L2: ‖a−b‖² = 2 − 2cos). Manhattan أوحش.
- Collaborative بـ3 saves: item-CF 0.610، SVD 0.560، user-CF 0.527. أقل من الـ skill-based، وبيضيف +0.012 جوه الـ hybrid.
- Robustness: لو نص المهارات اتحذف ومعاها junk بنفس القدر: 0.871 ← 0.725. وبـ CV فيه skill واحدة: 0.520.
- MMR (variety 0.3): NDCG 0.859 ← 0.824 والـ diversity 0.72 ← 0.75.
- Apriori لاقتراح الـ skill الجاية: Hit@5 = 0.44 قصاد 0.33 للـ baseline (الـ intervals بتتداخل شوية، فنقول "مكسب متواضع").
- k-means: k=8، purity 0.883، ARI 0.796 (عالية لأن الـ roles هي اللي مولّدة النص في الداتا الـ synthetic).
- الـ closed loop: الـ interview بيحسّن الترتيب بـ **+0.013 لـ +0.031** NDCG (بالأوزان المضبوطة). الأثر حقيقي بس صغير. قيمته الأكبر في الـ gaps وخطة المذاكرة.

> لو شغّلت الـ benchmark على داتا حقيقية، **كل رقم فوق بيتغير**. غيّره قبل ما تقوله.

## اللي ماعملناهوش (قوله بنفسك قبل ما يتسأل)

- **الداتا synthetic.** الشركات مخترعة والوصف متجمّع من قوالب، وكل وظيفة مكتوب عليها `source="synthetic-seed"`. بس المتطلبات **بتتطلّع بنفس الـ extractor** اللي هيشتغل على داتا حقيقية، فالـ pipeline حقيقي.
- مفيش مستخدمين حقيقيين. الأرقام المطلقة متفائلة (الكتالوج والـ personas مبنيين من نفس الـ role profiles). بنقارن **الطرق ببعض** وقوة تحمّلها للنويز، مش دقة على ناس حقيقيين.
- الـ adjacency table (أنهي roles قريبة من بعض) اللي بنبني عليها الـ ground truth **حكمنا إحنا**.
- مش معمول: **classification-based** (Sec 5) و **neural CF** (Ch 9). الأولى محتاجة labels شراء/تفاعل حقيقية، والتانية محتاجة تفاعلات حقيقية كتير، وإضافتهم كانت هتبقى ديكور.
- الـ lexicon فيه 82 skill بالإنجليزي بس. وظايف بكلمات تانية بتتقرأ ناقص.
- الـ CF مش ظاهر في الـ demo لأن الـ session فيها مستخدم واحد.

## كل ملف في `code/` جاي منين

| الملف في `code/` | الأصل في المشروع | الأجزاء |
|---|---|---|
| `part1_data_loading.py` | `masaar/recsys/data.py` | الملف كله |
| `part1_skills_lexicon.py` | `masaar/recsys/skills.py` | الملف كله |
| `part1_user_profile.py` | `masaar/recsys/profile.py` | الملف كله |
| `part1_synthetic_catalogue.py` | `masaar/recsys/seed_jobs.py` | الملف كله |
| `part2_catalog_and_fit_functions.py` | `masaar/recsys/base.py` | الملف كله |
| `part2_content_and_knowledge_based.py` | `masaar/recsys/models.py` | `_prof_vector`, `ContentRecommender`, `CoverageRecommender`, `KnowledgeBasedRecommender` |
| `part3_apriori_association_rules.py` | `masaar/recsys/models.py` | `apriori`, `association_rules`, `SkillRules`, `AprioriRecommender` |
| `part3_kmeans_job_families.py` | `masaar/recsys/models.py` | `JobClusters`, `ClusterRecommender` |
| `part4_popularity_cf_svd.py` | `masaar/recsys/models.py` | `PopularityRecommender`, `Interactions`, `_liked_vector`, `ItemCF`, `UserCF`, `SVDRecommender` |
| `part5_hybrid_and_mmr.py` | `masaar/recsys/models.py` | `DEFAULT_WEIGHTS`, `COLD_WEIGHTS`, `WEIGHTS_FILE`, `default_weights`, `blend`, `mmr_order`, `HybridRecommender` |
| `part5_closed_loop.py` | `masaar/recsys/loop.py` | الملف كله |
| `part5_link_to_interviewer.py` | `masaar/engine/adaptive.py` | `FOCUS_BONUS`, `candidate_logits` |
| `part5_link_from_career_hub.py` | `masaar/career_ui.py` | `_models`, `current_profile`, `_start_interview`, `_apply` |
| `part6_evaluation_benchmark.py` | `masaar/recsys/evaluate.py` | `Persona`, `make_persona`, `write_cv`, `observed_level`, `relevance`, `simulate_interactions`, `simulate_interview`, `ranking_metrics`, `rank`, `bootstrap_ci`, `paired_diff`, `Bench` |

## ترتيب القراءة (عشان كل واحد يقدر يشرح أي سطر)

1. `part1_skills_lexicon.py` (إزاي النص بقى topics) ← 2. `part1_user_profile.py` ← 3. `part2_catalog_and_fit_functions.py` (`requirement_fit`, `level_fit`) ← 4. `part2_content_and_knowledge_based.py` ← 5. `part3_apriori_association_rules.py` (`apriori()` الأول) ← 6. `part3_kmeans_job_families.py` ← 7. `part4_popularity_cf_svd.py` ← 8. `part5_hybrid_and_mmr.py` ← 9. `part5_closed_loop.py` ← 10. `part5_link_to_interviewer.py` ← 11. `part6_evaluation_benchmark.py`.

## أوامر

```bash
streamlit run app.py                                   # بيفتح على الـ Career Hub
python -m pytest tests/test_recsys.py -q               # تست الريكومندر لوحده
python -m masaar.recsys.evaluate                       # الـ benchmark، حوالي 45 ثانية، بيكتب docs/RECSYS_RESULTS.md
python -m masaar.recsys.evaluate --jobs postings.csv --write-weights   # نفسه على داتا حقيقية وبيحفظ الأوزان
```

> قبل المناقشة ماتشغّلش الـ benchmark على داتا جديدة إلا لو ناوي تغيّر كل الأرقام في العرض. الأمر بيعيد كتابة `docs/RECSYS_RESULTS.md` و `artifacts/recsys_weights.json`.

## دليل لكل جزء: التست اللي بيثبت الكلام (في `tests/test_recsys.py`)

| جزء | تستات |
|---|---|
| 1 | `test_extractor_finds_skills_and_ignores_boilerplate`, `test_keyword_stuffing_is_capped`, `test_seed_catalogue_is_labelled_reproducible_and_derived`, `test_csv_loader_detects_columns_and_builds_jobs`, `test_profile_blends_claim_and_evidence_and_never_mutates`, `test_profile_credits_proven_but_unclaimed_skills_and_averages_across_interviews` |
| 2 | `test_requirement_fit_is_monotone_and_bounded`, `test_level_fit_prefers_same_level_then_below_then_above`, `test_analyst_cv_gets_analyst_jobs`, `test_euclidean_ranks_like_cosine_on_normalised_tfidf`, `test_knowledge_based_constraints_sink_violations` |
| 3 | `test_apriori_matches_mlxtend_on_random_baskets_and_on_the_catalogue`, `test_association_rule_numbers_on_a_hand_example`, `test_skill_rules_infer_only_missing_skills`, `test_clusters_recover_role_families` |
| 4 | `test_collaborative_models_need_saves_and_use_them`, `test_cold_start_uses_popularity_and_level_only` |
| 5 | `test_hybrid_parts_sum_to_score_and_explanations_are_complete`, `test_mmr_with_exclusions_keeps_relevance`, `test_interview_plan_prefers_important_unknown_topics`, `test_run_iteration_shows_movement_and_leaves_input_alone`, `test_skill_gap_and_what_if_agree`, `test_focus_topics_default_is_a_no_op_and_bonus_is_applied`, `test_selected_job_steers_the_interview_and_the_report_flows_back` |
| 6 | `test_ranking_metrics_hand_checked`, `test_bootstrap_helpers`, `test_simulator_is_consistent`, `test_benchmark_runs_end_to_end_and_hybrid_beats_popularity` |

لو الدكتورة سألت "إزاي عارفين إنه صح؟" افتح التست المناسب وورّيها.
