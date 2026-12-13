# Architecture

```
app.py                         Streamlit UI: Career Hub · Interview · Dashboard · How it works, English/Arabic (design: docs/DESIGN.md)
masaar/
  question_bank.py             59 questions: 8 roles × 3 difficulties × 2 = 48 technical, 6 behavioral, 5 HR, each with concepts + model answer
  store.py                     SQLAlchemy models and repository (SQLite by default, any SQLAlchemy URL via MASAAR_DB_URL)
  training.py                  trains tokenizer, topic Transformer and MoE evaluator → artifacts/
  voice.py                     speech-to-text service (faster-whisper if installed)
  i18n.py, ui_text.py          Arabic labels, question translations, interface strings
  engine/
    toolkit.py                 loads models once: tokenizer, embedder, classifier, MoE
    embeddings.py              Sentence-Transformers or offline BPE TF-IDF
    evaluator.py               signals → rubric → expert panel → feedback
    adaptive.py                decision rules + decoding-based question selection
    prompts.py                 zero/few-shot prompts, context budget, JSON schema
    providers.py               BankProvider, LLMProvider (Anthropic), fallback handling
    interview.py               interview state machine
    report.py                  final report
  nn/                          from-scratch course components (tokenizer, word2vec, rnn: RNN/LSTM/GRU, transformer, lm, moe, decoding + beam search, lora, inference: KV cache/quantisation/pruning)
artifacts/                     trained weights + meta.json (regenerate with `python -m masaar.training`)
tests/                         50 tests: components, engine, persistence, UI in both languages
```

## Request flow for one answer

```
answer ──► evaluator.extract_signals
             ├─ concept matching (per sentence, negations ignored) ──► coverage, evidence, missing
             ├─ embeddings ──► similarity to model answer / question
             ├─ topic Transformer ──► confidence in the question's topic
             └─ text statistics + BPE tokens/word ──► validity, length, reasoning, specificity, …
         ──► rubric_from_features (official marks) ──► overall
         ──► MoEEvaluator (expert panel, router weights)
         ──► adaptive.decide ──► clarify | follow-up | harder | same | easier
         ──► provider.next_question (bank: scored + sampled; LLM: few-shot prompt → validated JSON → fallback)
         ──► store.save_answer
```

## Scoring methodology

All signals are in [0, 1]. Each criterion is a fixed formula, multiplied by **validity** so that gibberish, keyword lists or repeated words cannot score well.

| Criterion | Formula |
|---|---|
| Technical accuracy | validity × (0.60·coverage + 0.25·similarity to model answer + 0.15·topic confidence) |
| Relevance | validity × (0.45·topic confidence + 0.35·max(similarity to question, to model answer) + 0.20·coverage) |
| Depth | validity × (0.40·coverage + 0.25·length + 0.20·reasoning + 0.15·specificity) |
| Problem solving | validity × (0.35·coverage + 0.30·reasoning + 0.20·verification + 0.15·structure) |
| Communication | validity × (0.35·sentence shape + 0.30·structure + 0.20·length + 0.15·no filler) |
| Completeness | validity × (0.70·coverage + 0.30·length) |

**Overall = 0.25·technical + 0.15·(relevance + depth + problem solving + communication + completeness).**

Signals:
- *coverage* — share of the question's key concepts found in a sentence that is not a negation ("I don't know…")
- *validity* — stop-word ratio (real sentences), repetition, and BPE tokens per word (made-up words split into many tokens); multiplied by 0.25 when the answer is mostly the question's own words
- *length* — words ÷ target words for the question type and difficulty
- *reasoning / specificity / verification / structure / filler* — counts of explicit markers ("because", "for example", "test", "first", "um"…)
- *sentence shape* — average sentence length in a readable range

Each evaluation stores the signals, the formulas with the actual numbers, the evidence sentences, and the model answer, so every mark can be traced.

Calibration checks (see `tests/test_engine.py`): a strong answer scores 80–100, a partial answer 35–70, an off-topic answer < 30, gibberish < 5, keyword stuffing < 40, "I don't know" < 15, repeating the question < 25.

## Adaptive difficulty

Rules (work without any LLM): unclear/very short → ask again; ≥ 75 → harder; 50–75 with a missing concept → follow-up on that concept; 50–75 otherwise → same; < 50 → easier diagnostic question on the same topic. With fixed difficulty the level never changes, but follow-ups still happen.

Next question: each unasked candidate gets `logit = 2.0·[difficulty match] + 0.6·[new topic] + 1.0·[same topic when stepping down] + 0.5·[new topic when stepping up]`, then **five samples are drawn with temperature / top-k / top-p** (defaults 0.7 / 3 / 0.9) and the choice most samples agree on wins (**self-consistency**, Lecture 7). Bank questions are never repeated.

## Database design

| Table | Key columns | Notes |
|---|---|---|
| `interview_sessions` | candidate, role, level, kind, difficulty_mode, total_questions, provider, status, overall_score, created_at, completed_at | check constraints on status and question count |
| `interview_questions` | session_id → sessions, number, bank_id, text, topic, difficulty, source | source = bank / llm / followup / clarify |
| `candidate_answers` | question_id → questions (unique), text, mode, word_count | audio is never stored |
| `answer_evaluations` | answer_id → answers (unique), six criteria, overall, details (JSON) | check constraints 0–100 |
| `expert_evaluations` | evaluation_id → evaluations, expert, router_weight, scores (JSON) | one row per MoE expert |
| `interview_reports` | session_id → sessions (unique), data (JSON) | |
| `study_missions` | session_id → sessions (unique), days, daily_minutes, progress status | one personal mission per interview |
| `study_tasks` | mission_id → missions, day, type, linked concept, reason, status | checkable persisted 7/14-day plan |

All foreign keys cascade on delete. Switch to PostgreSQL by setting `MASAAR_DB_URL=postgresql+psycopg://…`.

## Technical decisions

- **Streamlit instead of React + FastAPI.** The project was already in Streamlit; a single Python process keeps the ML code, UI and tests in one place and runs anywhere with `pip install`. The engine is UI-independent (`masaar/engine`) and could be wrapped by FastAPI without changes.
- **No accounts.** Masaar is a local single-user practice tool; the candidate's name is entered at setup. Authentication is out of scope for a course on AI topics.
- **Persistent study plans.** The final report generates a deterministic 7/14-day mission. Task status is stored in SQLAlchemy and progress is visible on the report and dashboard.
- **Curated resources.** Free-resource metadata is schema-validated with Pydantic and matched to weak topics, language and level; links are verified by an explicit audit script.
- **Bilingual interface, English interview content.** The UI, translations, feedback, decisions and reports are in Arabic and English. Questions and answers stay in English, as in real technical interviews; marking Arabic answers would need an Arabic question bank and tokenizer training data.
- **Rubric is official, MoE advises.** A small MoE trained on synthetic data should not be the sole judge of a person's answer.


## Career Hub (recommender) and how it meets the interviewer

`masaar/recsys/` is torch-free (numpy, pandas, scikit-learn) and depends on the interviewer only through two plain structures: the interview **report** (`topic_scores`, `per_question`) flowing in through `UserProfile.apply_report`, and the `focus_topics` list flowing out through the interview config. `engine/adaptive.candidate_logits` adds a fixed bonus (`FOCUS_BONUS = 1.5`) to unasked questions on those topics; with no `focus_topics` the logits are identical to before (tested). The shared vocabulary is `question_bank.TOPICS`. `career_ui.py` only lays out what `recsys` returns. Details: `docs/RECSYS.md`.
