# Masaar · مسار — AI interview practice

<img src="assets/logo.svg" width="320" alt="Masaar · مسار">

Masaar runs realistic technical, behavioral and HR interviews for eight career paths, marks every answer on six criteria with the evidence shown, adapts the next question to how you answered, and keeps a history of your progress.

The interface is available in **English and Arabic** (toggle in the top bar); questions are asked in English, as in real technical interviews, with an Arabic translation shown under each one.

It is also the course project for **AIE417 Selected Topics in AI**: BPE, a GRU, the Transformer, Mixture of Experts, decoding strategies, self-consistency, prompting, KV cache, quantisation and LoRA are all implemented from scratch in PyTorch and used inside the product (Lectures 1–7). See [docs/COURSE_CONCEPT_MAPPING.md](docs/COURSE_CONCEPT_MAPPING.md).

It is also the project for **Recommender Systems**: the **Career Hub** recommends jobs from a CV, explains every ranking, starts an interview focused on the job you pick, and folds the interview result back into your profile. Design, data, results and limits: [docs/RECSYS.md](docs/RECSYS.md). **The bundled job postings are synthetic and every evaluation user is simulated**; see that file before quoting a number.

## The web app (new)

A React + TypeScript front end (`web/`) on a FastAPI server (`api/main.py`) that wraps the same `masaar` engine. The Streamlit app (`app.py`) still works unchanged.

**New: level-based course recommendations.** Masaar places you at Beginner, Intermediate or Advanced in each topic (from your interviews, an optional level check and your CV), then recommends free courses for your stop or the next one, with learning paths and *too easy / too hard* feedback that moves your level. How it works: [docs/COURSES.md](docs/COURSES.md).

```bash
pip install -r requirements.txt
cd web && npm install && npm run build && cd ..
uvicorn api.main:app --port 8000          # open http://localhost:8000
```

For development, run the API (`uvicorn api.main:app --port 8000`) and, in another terminal, `npm --prefix web run dev` (http://localhost:5173, proxies `/api` to port 8000).

Pages: **Your profile** (CV, target job, level check), **Courses** (level map, recommendations, learning paths), **Jobs** (hybrid job recommender with reasons and what-if), **Interview** (adaptive interview and report, "Add this to my profile"), **Progress** (history and trends). English and Arabic (RTL), phone layout, keyboard accessible. The profile is stored in the browser; interview reports go to `masaar.db`.

The logo concepts are in `brand/concepts/` (`concepts.png`). The app uses concept C.

## Run the Streamlit app

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Trained weights ship in `artifacts/`. If they are missing, the app trains them on first start (about 4 minutes on a laptop CPU), or run `python -m masaar.training`.

**Quick check that everything works:** start an interview, open *Try it with a sample answer*, and submit a strong, a partial and a weak answer. Hand-written answers with their real scores are in [SAMPLE_ANSWERS.md](SAMPLE_ANSWERS.md).

## Pages

- **Career Hub / مركز المسار** — paste a CV, get ranked jobs with the reasons, pick one and be interviewed for it, then see how your profile and ranking changed; skill gaps, what-if, free resources, upload your own postings CSV.
- **Interview / المقابلة** — configure role, level, type, difficulty and length; answer by typing or speaking; see each mark and the reason for the next question; get a full report with the expert panel and a study plan.
- **Dashboard / لوحة المتابعة** — interviews taken, average and best score, progress over time, average per criterion, weakest topics, and every past report.
- **How it works / كيف يعمل** — eleven live stages, each labelled with its lecture, that run the course models on any answer: BPE tokens; Word2Vec neighbours; RNN → LSTM → GRU → Transformer with attention heat-maps; sentence embeddings and retrieval; the rubric with its formulas; the MoE expert panel; decoding and self-consistency for the next question; a tiny pre-trained LM with perplexity, greedy vs beam vs sampling; the prompt and context window; KV cache / GQA / INT8 quantisation / pruning; and a LoRA fine-tune.

### Ideas taken from real products
- **Google Interview Warmup** — the key terms the marker found are highlighted in your answer.
- **Yoodli** — filler-word count, word count and time per answer after every submission.
- **Final Round AI** — a readiness verdict at the end (interview-ready / almost there / keep practising / build the basics).
- **Real interviews** — a live timer per question, answer tips (STAR for behavioral questions), follow-ups on what you missed.

## Optional services

Copy `.env.example` to `.env` (or set the variables in your shell).

| Variable | Effect |
|---|---|
| `ANTHROPIC_API_KEY` | Next questions are written by an LLM with a few-shot prompt; any failure falls back to the bank. The UI shows which. |
| `MASAAR_LLM_MODEL` | Model name for the LLM provider (default `claude-haiku-5-5`). |
| `MASAAR_EMBEDDINGS` | `auto` (default) uses Sentence-Transformers if installed, `local` forces the offline BPE TF-IDF embeddings. |
| `MASAAR_DB_URL` | Any SQLAlchemy URL (default `sqlite:///masaar.db`). |
| `MASAAR_WHISPER_MODEL` | Speech-to-text model when `faster-whisper` is installed (default `base.en`). |

Without any of these the app runs fully offline.

## Voice

- **Text-to-speech:** "Read the question aloud" uses the browser's Web Speech API.
- **Recording:** the microphone recording can be played back; it is processed in memory and never stored.
- **Speech-to-text:** `pip install faster-whisper` enables transcription. Without it the app says so and asks you to type what you said.
- **Sample audio:** `python scripts/make_audio_samples.py` writes the interview introduction, a technical question and feedback to `assets/audio_samples/` using your operating system's speech engine (`pip install pyttsx3`; works offline on Windows and macOS, needs `espeak` on Linux).

## Tests

```bash
pytest -q
```

100 tests cover the Career Hub and recommender (skill extraction, every model, Apriori against mlxtend, metrics checked by hand, the closed loop and its link to the interviewer, the full UI flow), Lab 5 training optimisations, the grader-vs-human harness, and the from-scratch components (attention matches PyTorch, causal masking, GQA shapes, MoE routing and aux loss, decoding filters, LoRA, KV cache equality, quantisation), the RNN/LSTM/GRU cells, Word2Vec, beam search, pruning, the tiny LM's perplexity, self-consistency, the evaluator's calibration (strong / partial / off-topic / gibberish / keyword stuffing / "I don't know" / repeating the question), bilingual feedback, adaptive rules, prompt budgeting and schema validation, LLM fallback, persistence, and the UI flows in both languages.

## More commands

```bash
python -m masaar.recsys.evaluate        # recommender benchmark (~45 s) -> docs/RECSYS_RESULTS.md
python -m masaar.nn.training_opts       # Lab 5: accumulation, checkpointing, bf16 -> docs/LAB5_RESULTS.md
python -m masaar.grader_eval --help     # grader vs human raters: build the sheets, then score
```

## Documentation

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — modules, scoring methodology, adaptive logic, database design, decisions
- [docs/COURSE_CONCEPT_MAPPING.md](docs/COURSE_CONCEPT_MAPPING.md) — every course concept → file → role in the app
- [PROJECT_STATUS.md](PROJECT_STATUS.md) — what is done, what is optional, known limits
- [docs/RECSYS.md](docs/RECSYS.md) — the career recommender: design, data, results, limits ([results tables](docs/RECSYS_RESULTS.md))
- [docs/LAB5_RESULTS.md](docs/LAB5_RESULTS.md) — gradient accumulation, checkpointing, bf16, measured
- [docs/DISCUSSION_GUIDE.md](docs/DISCUSSION_GUIDE.md) — rubric mapping, demo script, Q&A, work split for the discussion
- [discussion_recommender/](discussion_recommender/README.md) and [discussion_selected_topics/](discussion_selected_topics/README.md) — one folder per course: its part of the code (read-only copies, kept in sync by `scripts/build_discussion_folders.py`), expected questions with answers, and who explains which part
- [SAMPLE_ANSWERS.md](SAMPLE_ANSWERS.md) — answers to try, with the scores the system actually gives them
