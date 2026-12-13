# Recommender benchmark - auto-generated, do not edit by hand

Data source: **synthetic-seed (simulated)** (128 jobs). Simulated personas: 300 test, 150 for tuning (never used for testing), 400 simulated users in the interaction log. Seed 0. K = 10. Runtime 41.7 s.

> Users are simulated and ground truth is role family + level (see `masaar/recsys/evaluate.py`). Compare methods, do not read absolute values as accuracy on real people. Brackets are 95 % bootstrap confidence intervals over personas. A model with nothing to personalise on in a scenario (e.g. content-based with no CV) is left out of that table.


## Scenario A - no information about the user (true cold start; only the stated level is known)

| Model | NDCG@10 | Precision@10 | Recall@10 | MAP@10 | HitRate@10 | Level OK | Coverage | Diversity |
|---|---|---|---|---|---|---|---|---|
| popularity | 0.200 [0.183, 0.217] | 0.230 | 0.096 | 0.143 | 0.707 | 0.84 | 0.08 | 0.84 |
| knowledge-based | 0.217 [0.204, 0.230] | 0.259 | 0.125 | 0.122 | 0.950 | 0.97 | 0.16 | 0.86 |
| hybrid (prior weights) | 0.231 [0.214, 0.250] | 0.272 | 0.118 | 0.173 | 0.757 | 0.92 | 0.12 | 0.84 |
| hybrid (tuned) | 0.231 [0.214, 0.250] | 0.272 | 0.118 | 0.173 | 0.757 | 0.92 | 0.12 | 0.84 |
| hybrid (tuned + MMR 0.3) | 0.220 [0.204, 0.238] | 0.251 | 0.108 | 0.151 | 0.790 | 0.89 | 0.11 | 0.86 |

## Scenario B - the user pasted a CV (no saved jobs)

| Model | NDCG@10 | Precision@10 | Recall@10 | MAP@10 | HitRate@10 | Level OK | Coverage | Diversity |
|---|---|---|---|---|---|---|---|---|
| popularity | 0.200 [0.183, 0.217] | 0.230 | 0.096 | 0.143 | 0.707 | 0.84 | 0.08 | 0.84 |
| content-cosine | 0.431 [0.411, 0.452] | 0.502 | 0.238 | 0.376 | 0.990 | 0.74 | 0.95 | 0.74 |
| content-euclidean | 0.431 [0.411, 0.452] | 0.502 | 0.238 | 0.376 | 0.990 | 0.74 | 0.95 | 0.74 |
| content-manhattan | 0.314 [0.295, 0.333] | 0.353 | 0.162 | 0.233 | 0.950 | 0.75 | 0.63 | 0.84 |
| coverage | 0.537 [0.518, 0.556] | 0.634 | 0.306 | 0.496 | 0.997 | 0.73 | 1.00 | 0.70 |
| knowledge-based | 0.699 [0.682, 0.716] | 0.797 | 0.405 | 0.728 | 1.000 | 0.97 | 1.00 | 0.73 |
| apriori | 0.460 [0.440, 0.480] | 0.539 | 0.258 | 0.403 | 0.990 | 0.72 | 1.00 | 0.74 |
| cluster | 0.555 [0.533, 0.576] | 0.657 | 0.316 | 0.529 | 0.993 | 0.73 | 1.00 | 0.69 |
| hybrid (prior weights) | 0.715 [0.696, 0.732] | 0.774 | 0.385 | 0.705 | 1.000 | 0.89 | 1.00 | 0.71 |
| hybrid (tuned) | 0.859 [0.839, 0.878] | 0.875 | 0.449 | 0.852 | 1.000 | 0.98 | 1.00 | 0.72 |
| hybrid (tuned + MMR 0.3) | 0.824 [0.804, 0.842] | 0.845 | 0.434 | 0.805 | 1.000 | 0.99 | 1.00 | 0.75 |

## Scenario C - CV plus three saved jobs (one of them a mistake half of the time)

| Model | NDCG@10 | Precision@10 | Recall@10 | MAP@10 | HitRate@10 | Level OK | Coverage | Diversity |
|---|---|---|---|---|---|---|---|---|
| popularity | 0.199 [0.183, 0.217] | 0.218 | 0.103 | 0.132 | 0.677 | 0.84 | 0.10 | 0.84 |
| content-cosine | 0.419 [0.398, 0.441] | 0.461 | 0.248 | 0.342 | 0.973 | 0.72 | 0.96 | 0.74 |
| content-euclidean | 0.419 [0.398, 0.441] | 0.461 | 0.248 | 0.342 | 0.973 | 0.72 | 0.96 | 0.74 |
| content-manhattan | 0.301 [0.282, 0.321] | 0.320 | 0.165 | 0.209 | 0.930 | 0.74 | 0.64 | 0.85 |
| coverage | 0.533 [0.512, 0.554] | 0.601 | 0.332 | 0.467 | 0.997 | 0.70 | 1.00 | 0.71 |
| knowledge-based | 0.702 [0.684, 0.720] | 0.753 | 0.441 | 0.694 | 1.000 | 0.97 | 1.00 | 0.74 |
| apriori | 0.455 [0.435, 0.476] | 0.507 | 0.279 | 0.376 | 0.990 | 0.71 | 1.00 | 0.74 |
| cluster | 0.549 [0.526, 0.572] | 0.623 | 0.342 | 0.499 | 0.993 | 0.70 | 1.00 | 0.69 |
| item-cf | 0.610 [0.588, 0.633] | 0.638 | 0.378 | 0.551 | 1.000 | 0.93 | 1.00 | 0.80 |
| user-cf | 0.527 [0.505, 0.549] | 0.546 | 0.321 | 0.438 | 1.000 | 0.90 | 1.00 | 0.81 |
| svd | 0.560 [0.536, 0.586] | 0.576 | 0.341 | 0.479 | 0.987 | 0.91 | 0.95 | 0.80 |
| hybrid (prior weights) | 0.731 [0.712, 0.748] | 0.745 | 0.427 | 0.694 | 1.000 | 0.88 | 1.00 | 0.71 |
| hybrid (tuned) | 0.872 [0.854, 0.888] | 0.849 | 0.504 | 0.843 | 1.000 | 0.97 | 1.00 | 0.73 |
| hybrid (tuned + MMR 0.3) | 0.837 [0.818, 0.853] | 0.818 | 0.487 | 0.795 | 1.000 | 0.98 | 1.00 | 0.76 |

(`Level OK` = share of the top 10 within one level of the persona's true level. `Coverage` = share of the catalogue that appears in at least one persona's list. `Diversity` = 1 - mean pairwise TF-IDF cosine inside a list.)

Note: content-euclidean ranks exactly like content-cosine because TF-IDF vectors are L2-normalised (||a-b||^2 = 2 - 2cos(a,b)), so the two are monotone transforms of each other. Manhattan is genuinely different.


## Paired comparisons on the same test personas (NDCG@10 difference, 95 % CI, share of resamples where the first is not better)

| Comparison | difference | 95 % CI | not better |
|---|---|---|---|
| hybrid (tuned) vs knowledge-based [cv] | +0.161 | [+0.141, +0.179] | 0.000 |
| hybrid (tuned) vs hybrid (prior weights) [cv] | +0.144 | [+0.128, +0.160] | 0.000 |
| hybrid (prior weights) vs knowledge-based [cv] | +0.016 | [-0.003, +0.034] | 0.046 |
| hybrid (tuned) vs knowledge-based [cv+saves] | +0.171 | [+0.152, +0.188] | 0.000 |
| hybrid (tuned) vs hybrid (prior weights) [cv+saves] | +0.142 | [+0.127, +0.156] | 0.000 |
| hybrid (prior weights) vs knowledge-based [cv+saves] | +0.029 | [+0.010, +0.046] | 0.002 |

## Hybrid weights

Prior (written before any run): `{"coverage": 0.4, "content": 0.2, "level": 0.15, "apriori": 0.1, "cluster": 0.05, "popularity": 0.05, "cf": 0.05}`  
Tuned by random search on the tuning personas: `{"coverage": 0.002, "content": 0.097, "level": 0.325, "apriori": 0.066, "cluster": 0.395, "popularity": 0.017, "cf": 0.098}`  
Tuning-set NDCG: prior 0.693 -> tuned 0.856. Held-out test NDCG (CV and CV+saves pooled): prior 0.721, tuned 0.866.

Caveat: the tuned weights learn the structure of the simulator (ground truth = role + level, and the synthetic catalogue was built from role profiles). On a real catalogue run the benchmark again; it re-tunes and rewrites `artifacts/recsys_weights.json`, which the app loads.


## Ablation - tuned weights (held-out personas, CV and CV+saves pooled)

| Variant | NDCG@10 | change vs full |
|---|---|---|
| full | 0.866 |  |
| without coverage | 0.866 | -0.000 |
| without content | 0.875 | +0.009 |
| without level | 0.614 | -0.252 |
| without apriori | 0.870 | +0.004 |
| without cluster | 0.740 | -0.126 |
| without popularity | 0.866 | -0.000 |
| without cf | 0.854 | -0.012 |
| only coverage | 0.533 | -0.332 |
| only content | 0.426 | -0.440 |
| only level | 0.282 | -0.584 |
| only apriori | 0.456 | -0.410 |
| only cluster | 0.551 | -0.315 |
| only popularity | 0.200 | -0.666 |
| only cf | 0.371 | -0.495 |

## Ablation - prior weights (held-out personas, CV and CV+saves pooled)

| Variant | NDCG@10 | change vs full |
|---|---|---|
| full | 0.721 |  |
| without coverage | 0.691 | -0.029 |
| without content | 0.798 | +0.077 |
| without level | 0.557 | -0.164 |
| without apriori | 0.741 | +0.020 |
| without cluster | 0.715 | -0.006 |
| without popularity | 0.722 | +0.001 |
| without cf | 0.711 | -0.010 |
| only coverage | 0.533 | -0.187 |
| only content | 0.426 | -0.295 |
| only level | 0.282 | -0.439 |
| only apriori | 0.456 | -0.265 |
| only cluster | 0.551 | -0.170 |
| only popularity | 0.200 | -0.521 |
| only cf | 0.371 | -0.350 |

## Robustness to a bad CV (NDCG@10; x = share of true skills dropped = share of junk skills added)

| noise | popularity | content-cosine | coverage | knowledge-based | apriori | hybrid (prior weights) | hybrid (tuned) |
|---|---|---|---|---|---|---|---|
| 0.0 | 0.204 | 0.433 | 0.513 | 0.720 | 0.469 | 0.720 | 0.871 |
| 0.15 | 0.194 | 0.432 | 0.521 | 0.723 | 0.455 | 0.700 | 0.863 |
| 0.3 | 0.225 | 0.391 | 0.508 | 0.650 | 0.433 | 0.677 | 0.823 |
| 0.5 | 0.189 | 0.320 | 0.425 | 0.563 | 0.341 | 0.575 | 0.725 |
| 0.7 | 0.210 | 0.253 | 0.294 | 0.390 | 0.246 | 0.383 | 0.497 |

## Sparse CV (NDCG@10; the CV lists only n skills)

| n skills | content-cosine | coverage | knowledge-based | apriori | hybrid (prior weights) | hybrid (tuned) |
|---|---|---|---|---|---|---|
| 1 | 0.216 | 0.276 | 0.345 | 0.244 | 0.370 | 0.520 |
| 2 | 0.284 | 0.342 | 0.427 | 0.321 | 0.445 | 0.585 |
| 4 | 0.316 | 0.406 | 0.529 | 0.326 | 0.530 | 0.716 |
| 6 | 0.386 | 0.491 | 0.634 | 0.416 | 0.638 | 0.826 |
| all | 0.447 | 0.533 | 0.726 | 0.496 | 0.713 | 0.878 |

## Closed loop: does an interview improve the recommendations?

Weak-CV personas (30 % of true skills missing, 30 % junk added). Same recommender, same persona, before and after one simulated interview folded in with `UserProfile.apply_report`. Interview score = 100 x true proficiency + Gaussian noise (sigma). Two interview policies: **targeted** = the user opens the top recommended job and the interviewer probes that job's topics (`loop.interview_plan`, what the product does); **untargeted** = the 3 topics the CV claims most plus random others. Default is 6 topics; the last rows vary the number of topics at sigma 15.


**tuned weights** - NDCG@10 before any interview: **0.842**

| interview policy | sigma | topics | NDCG@10 after | change | 95 % CI of change | share without gain |
|---|---|---|---|---|---|---|
| targeted | 5 | 6 | 0.872 | +0.030 | [+0.021, +0.040] | 0.000 |
| targeted | 15 | 6 | 0.865 | +0.023 | [+0.014, +0.031] | 0.000 |
| targeted | 25 | 6 | 0.864 | +0.022 | [+0.010, +0.034] | 0.000 |
| targeted | 40 | 6 | 0.855 | +0.013 | [+0.000, +0.026] | 0.022 |
| targeted | 15 | 3 | 0.858 | +0.015 | [+0.008, +0.023] | 0.000 |
| targeted | 15 | 10 | 0.873 | +0.031 | [+0.021, +0.042] | 0.000 |
| untargeted | 5 | 6 | 0.864 | +0.022 | [+0.013, +0.032] | 0.000 |
| untargeted | 15 | 6 | 0.861 | +0.019 | [+0.008, +0.030] | 0.001 |
| untargeted | 25 | 6 | 0.849 | +0.006 | [-0.006, +0.018] | 0.153 |
| untargeted | 40 | 6 | 0.837 | -0.005 | [-0.017, +0.006] | 0.806 |
| untargeted | 15 | 3 | 0.853 | +0.011 | [+0.003, +0.020] | 0.006 |
| untargeted | 15 | 10 | 0.875 | +0.033 | [+0.022, +0.044] | 0.000 |

**prior weights** - NDCG@10 before any interview: **0.651**

| interview policy | sigma | topics | NDCG@10 after | change | 95 % CI of change | share without gain |
|---|---|---|---|---|---|---|
| targeted | 5 | 6 | 0.693 | +0.041 | [+0.031, +0.051] | 0.000 |
| targeted | 15 | 6 | 0.694 | +0.042 | [+0.032, +0.052] | 0.000 |
| targeted | 25 | 6 | 0.679 | +0.027 | [+0.017, +0.039] | 0.000 |
| targeted | 40 | 6 | 0.674 | +0.022 | [+0.011, +0.033] | 0.000 |
| targeted | 15 | 3 | 0.667 | +0.016 | [+0.009, +0.023] | 0.000 |
| targeted | 15 | 10 | 0.696 | +0.045 | [+0.034, +0.057] | 0.000 |
| untargeted | 5 | 6 | 0.679 | +0.027 | [+0.018, +0.036] | 0.000 |
| untargeted | 15 | 6 | 0.674 | +0.023 | [+0.014, +0.032] | 0.000 |
| untargeted | 25 | 6 | 0.674 | +0.023 | [+0.012, +0.033] | 0.000 |
| untargeted | 40 | 6 | 0.642 | -0.009 | [-0.023, +0.004] | 0.905 |
| untargeted | 15 | 3 | 0.661 | +0.010 | [+0.005, +0.015] | 0.000 |
| untargeted | 15 | 10 | 0.696 | +0.045 | [+0.033, +0.057] | 0.000 |

## Next-skill suggestions (Apriori rules vs most-common-skills baseline)

A third of each persona's CV skills hidden, 5 suggestions from the rest (300 personas).

| Method | Hit@5 | Recall@5 |
|---|---|---|
| apriori | 0.440 [0.387, 0.497] | 0.148 [0.127, 0.170] |
| popular-skills | 0.330 [0.280, 0.387] | 0.103 [0.085, 0.121] |

## Unsupervised job families (k-means)

Silhouette picked k = 8; purity against role labels 0.883, adjusted Rand index 0.796 (on synthetic data the roles are generated from skill profiles, so expect this to be high).

