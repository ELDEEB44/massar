# Discussion guide — both courses, Wednesday

One platform, two courses. The thread to keep pulling in the discussion: **a skill profile feeds the recommender, the recommender picks the interview, the interview updates the profile.**

## 1. What each course sees (Lab 8 rubric, 10 points)

| Rubric item | Points | Evidence in the project | Honest gap |
|---|---|---|---|
| Completeness | 3 | Full loop runs in the app: CV → ranked jobs with reasons → "Interview me for this job" → report → "Add this interview to my profile" → new ranking, skill gaps, what-if, study resources (`tests/test_app.py` drives this end to end) | Job catalogue is synthetic until you load a real CSV |
| Course techniques | 3 | Selected Topics: BPE, Word2Vec, RNN/LSTM/GRU, Transformer, MoE, decoding, self-consistency, tiny LM, KV cache, GQA/MQA, INT8, pruning, LoRA, **training optimisations (Lab 5)** in `nn/training_opts.py`. Recommender: popularity, memory CF, SVD, knowledge-based, case-based, Apriori, content-based, clustering, hybrid | No RAG, ReAct, CoT, SFT/QLoRA; see section 4 for what is justified and what is left out on purpose |
| Evaluation rigor | 2 | Fixed persona set, objective metrics with bootstrap CIs, fair baselines, ablations, noise and sparsity sweeps, closed-loop experiment (`docs/RECSYS_RESULTS.md`); Lab 5 equivalence and cost measurements (`docs/LAB5_RESULTS.md`); grader-vs-human harness | Users are simulated; human agreement for the grader is **not measured until the team labels answers** (section 3) |
| Report and limitations | 1 | `docs/RECSYS.md` limits section; diagnostic findings below | — |
| Presentation and Q&A | 1 | Every member must be able to explain every part (section 5) | — |

Intro pillars for the first slide: **Problem** — candidates do not know which jobs fit them, nor what to practise. **User** — a student or junior choosing a first role. **Data** — job postings (CSV) and the user's CV and interview answers. **Success metric** — NDCG@10 for the ranking; Spearman agreement with human raters for the grader.

## 2. Five-minute demo

1. Open the app (it starts on the Career Hub). Point at the dashed note: the catalogue is synthetic. Click *Use a sample CV*.
2. Ranked jobs appear on the route line with the skills you cover, your gaps and whether the level fits. Click a job: the panel on the right gives the reasons in plain sentences, and *How this score is made* opens the stacked bar (which signal contributed). *Not for me* only hides a job; it does not teach the recommender anything, say so if asked. Switch the method selector to show *Popularity* vs *Content-based* vs *Hybrid* — say what each one uses.
3. Click *Interview me for this job* on the top job. The banner says which topics the interview will focus on. Answer two or three questions (the *Strong / Partial / Weak answer* buttons are fine for a demo, say so).
4. After the report, *Back to the Career Hub* → *Add this interview to my profile*. Show **what the interview changed**: the claimed-vs-measured rows (what the CV said against what the interview showed), your fit for that job before → after, the re-ranked jobs with up/down/new badges, and the single next step.
5. Scroll to *What to learn first*: ranked gaps, the what-if sentence, free resources, and the association-rule chips. Open *How well does this work?* and state the caveat out loud before anyone asks.

Record this as a video as the fallback (Lab 8 allows it).

## 3. To do before Wednesday (in this order)

1. **Real data (30 min).** Download a job-postings CSV. Run `python -m masaar.recsys.evaluate --jobs your.csv --write-weights`, read `docs/RECSYS_RESULTS.md`, and replace every number you quote. If the tuned weights are very different, say why.
2. **Label answers (90 min, six people).** `python -m masaar.grader_eval questions`; each person answers ~8 questions in their own words; `rating` builds the anonymous rating sheet; three people rate each answer 0–100 (nobody rates their own); `score` writes `docs/GRADER_RESULTS.md`. Report the result whichever way it comes out; a weak grader with a clear diagnosis is a valid finding.
3. Re-run `python -m pytest -q`, `python -m masaar.nn.training_opts` if you changed training code.
4. Rehearse the Q&A below. Record the backup video.

## 4. What was deliberately not built

The Lab 8 rule is "you don't need every technique, just the right ones". Left out on purpose: RAG and a cross-encoder reranker (would need a document corpus that the product does not have), ReAct/agents (no tool the product needs), SFT/QLoRA on a real model (no GPU, no dataset; LoRA is shown on the tiny classifier), neural collaborative filtering (needs real interactions). If asked "why not X": the product has no problem that X solves, and adding it would be decoration. If a grader wants one, the closest honest extension is retrieval over the study-resource catalogue with a hit@k measurement.

## 5. Q&A — straight answers

- **Is the data real?** The bundled postings are synthetic and labelled so. The code path is the real one: requirements are derived from text by the same extractor. Numbers on real postings are in the results file once step 1 is done.
- **Your accuracy is high, why?** Simulated users and a catalogue built from the same role profiles make absolute numbers optimistic. We compare methods and robustness, and say so on the results page.
- **Hybrid barely beats knowledge-based with your prior weights?** Correct (+0.016, interval includes zero). The prior was a guess. Tuning on separate personas lifts held-out NDCG from 0.721 to 0.866.
- **Why does coverage have weight ≈ 0 after tuning?** On the simulator the level and job-family signals already identify the role; coverage is redundant there. It still produces the explanations and the skill gaps. On real data the weights should be re-tuned.
- **Why not collaborative filtering in the live demo?** It needs many users' saves. It is implemented and evaluated offline on simulated users: it helps when saves exist and is weaker than skill-based methods.
- **Does the interview really improve recommendations?** Slightly: +0.013 to +0.031 NDCG with the tuned weights (+0.016 to +0.045 with the prior), more with more topics, barely any with a very noisy grader (σ = 40). Its main value is the gap analysis and the study plan.
- **Is the grader accurate?** Until step 3.2 is done we only know it separates strong, partial and weak answers written from the reference; that proves little. Say that, then show the human-agreement result.
- **Why is Euclidean identical to cosine?** TF-IDF vectors are L2-normalised, so ‖a−b‖² = 2 − 2cos(a, b): a monotone transform. Manhattan differs.
- **What did the AI write?** State it plainly at the start (Lab 1 requires acknowledging AI assistance). Be ready to explain any line: reading order below.

## 6. Reading order, so everyone can explain the code

1. `recsys/skills.py` — how text becomes topic strengths.  2. `recsys/profile.py` — claims vs evidence.  3. `recsys/base.py` — `requirement_fit`, `level_fit`.  4. `recsys/models.py` — one class per course technique; `apriori()` first.  5. `recsys/loop.py` — the loop.  6. `engine/adaptive.py` `candidate_logits` — the `focus_topics` bonus.  7. `recsys/evaluate.py` — personas, ground truth, metrics.  8. `nn/training_opts.py` — accumulation, checkpointing.  9. `grader_eval.py`.

## 7. Split

The split for each team is in `discussion_recommender/TEAM_SPLIT.md` (six people) and `discussion_selected_topics/TEAM_SPLIT.md` (five people).
