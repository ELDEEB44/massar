# Project status

## Product audit (30 Nov 2026)

### What is strong
- The core interview loop is complete: configuration, adaptive questions, follow-ups, scoring, final report and SQL-backed history.
- The rubric is explainable and grounded in answer concepts and evidence; the MoE is clearly presented as advice rather than the final judge.
- The PyTorch implementation is unusually complete for a course project and is connected to visible product demonstrations instead of being isolated demos.
- English and Arabic coverage already exists across questions, decisions, reports and interface strings.
- The project has broad test coverage across the engine, persistence, course components and Streamlit flows.

### Weaknesses found
- The UI needs a single design-token and reusable card system; many surfaces currently have one-off CSS and some raw Streamlit widgets.
- The top-level language handling is present, but several dashboard, chart and How it works labels still need RTL-first review.
- The setup and answer controls use `st.pills`, which currently produces unstable AppTest widget serialization on the installed Streamlit version.
- The app has no next-step learning mission, free-resource catalogue or task-progress persistence after the report.
- Product confidence would improve with one weak-concept practice loop, interview presets, streaks and a stronger answer-improvement view.
- There is no automated resource-link verification, and PDF export and favicon assets are not yet present.
- The study of 50 existing tests reported 44 passing and 6 app-flow failures at baseline. All six failures are UI test compatibility failures rather than engine failures.

### Priority changes
1. Establish theme tokens and reusable framed-section components.
2. Fix and pass all Streamlit AppTest flows in both languages.
3. Add a persistent 7/14-day study mission and curated free-resource catalogue.
4. Add weak-area practice, presets, streak/achievement signals and explainable score confidence.
5. Upgrade logo/favicon assets, export formats and responsive/RTL behavior.

## Current delivery update
- Added a persistent 7/14-day personal study mission with 30/60/120-minute daily plans, task completion, progress and resource recommendations.
- Added a validated free-resource catalogue with Arabic preference, topic/level matching and de-duplicated URLs.
- Added 32px/192px favicon assets and a polished full logo/mark.
- Added interview presets, dashboard practice streak and rubric/MoE score-confidence reporting.
- Added reusable theme tokens and frame primitives for consistent cards, chips and responsive surfaces.
- Fixed theme CSS being rendered as page text; replaced the pale canvas with a deep, multicolour gradient and tinted glass-style cards.
- Reframed "What to practise next", missed concepts and topics-to-review; concepts now render as distinct, readable chips.
- Route redesign: one light theme replaces the earlier dark gradient/glass styling (`masaar/theme.py`, `docs/DESIGN.md`); Career Hub rebuilt around a route list and detail panel; phone and Arabic layouts checked in a browser at 390 px and 1360 px.
- Resource audit script verified 40 of 48 catalogue URLs; 8 remain explicitly unverified and are not presented as verified.
- Baseline and expanded suite: 56 tests passing.

## Done and tested
- Interface in English and Arabic (RTL), with Arabic translations of every bank question and Arabic feedback, decisions and reports.
- Interview setup: 8 roles, 4 levels, 4 interview types, adaptive or fixed difficulty, 3–10 questions, decoding settings.
- Interview engine: state machine, follow-ups on missing concepts, ask-again on unclear answers, harder/easier steps, no repeated questions.
- Evaluation: six criteria, transparent rubric with stored formulas and evidence, MoE expert panel.
- Report: overall and per-criterion marks, expert panel, missed concepts, topics to review, study plan, adaptation trail, question-by-question detail with model answers, JSON export.
- Dashboard: totals, average and best score, trend, average per criterion, weakest topics, all sessions, reopen reports.
- Product features modelled on Google Interview Warmup, Yoodli and Final Round AI: highlighted key terms, filler-word count, time per answer, live timer, answer tips, readiness verdict.
- Demo answers inside the interview (strong / partial / weak) and SAMPLE_ANSWERS.md with measured scores.
- How it works: eleven live stages, labelled by lecture (L1–L7), covering every implemented course concept.
- Persistence: SQLAlchemy models with constraints and cascades.
- From-scratch PyTorch: BPE, Word2Vec, RNN/LSTM/GRU, Transformer, a pre-trained tiny LM, beam search, pruning, (MHA/GQA/MQA, KV cache), MoE with aux loss, decoding, self-consistency, LoRA, INT8 quantisation.
- 50 automated tests passing (`pytest -q`).

## Optional (works when configured, not exercised in our test environment)
- LLM question generation (`ANTHROPIC_API_KEY`). The fallback path and JSON validation are tested with a fake client; the live API call was not run.
- Sentence-Transformer embeddings (`pip install sentence-transformers`). Tested path is the offline BPE TF-IDF embedder.
- Speech-to-text (`pip install faster-whisper`) and audio sample generation (`pyttsx3`).

## Known limits
- Questions and answers are in English (as in technical interviews); the interface, translations and feedback are bilingual. Arabic answers are not marked.
- No user accounts (single-user local tool).
- The topic Transformer's 97.9 % (and the GRU's 93.3 %) accuracy is on augmented variations of bank text, not on independent real answers.
- The tiny LM is trained on ~5k tokens, so its text is only partly fluent (held-out perplexity 364); it is there to show pre-training, perplexity and decoding, not to write questions.
- The MoE is trained on synthetic answers to reproduce the rubric; it advises and does not set the official score.
- The question bank has 6 technical questions per role, plus 6 behavioral and 5 HR. Long technical interviews rely on follow-ups and may end early when the bank for a role is used up (the report says so).


## Career Hub and recommender (added for the Recommender Systems course)
- Done and tested: skill extraction, profile with interview evidence, nine recommenders, hybrid with explanations, closed loop, Career Hub page, benchmark with ablations and sweeps, Lab 5 measurements, grader-vs-human harness (92 tests in total).
- **Not done:** no real job postings were used anywhere (the bundled 128 are synthetic and labelled); no human ratings of the grader exist yet; no real users. Every recommender number comes from simulated personas.
- Known limits: 82-skill lexicon; real-posting level and role inferred from titles; hybrid weights tuned on synthetic data must be re-tuned on real data; one user per demo session, so collaborative filtering is evaluated offline only; neural CF and the buy-propensity model were not built. Full list in `docs/RECSYS.md`.
