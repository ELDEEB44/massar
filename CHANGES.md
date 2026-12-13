# What changed in this version

Everything from the original Masaar project still works; the original 56 tests still pass unchanged.

## Added
- `masaar/recsys/` — the career recommender (skills, profile, nine recommenders, hybrid, closed loop, benchmark). Design and results: `docs/RECSYS.md`, `docs/RECSYS_RESULTS.md`.
- `masaar/career_ui.py` — the Career Hub page (opens first).
- `masaar/nn/training_opts.py` — Lab 5: gradient accumulation, checkpointing, bf16, measured. Results: `docs/LAB5_RESULTS.md`.
- `masaar/grader_eval.py` — grader vs human raters protocol (needs the team's labels; contains no data).
- `tests/test_recsys.py` and new tests in `test_app.py`, `test_nn.py`, `test_engine.py`.
- `docs/RECSYS.md`, `docs/RECSYS_RESULTS.md`, `docs/LAB5_RESULTS.md`, `docs/DISCUSSION_GUIDE.md`, `artifacts/recsys_benchmark.json`, `artifacts/recsys_weights.json`, `artifacts/lab5_results.json`.

## Modified (small)
- `masaar/engine/adaptive.py` — optional `focus_topics` argument on `candidate_logits` / `choose_next` (+1.5 for uncovered topics of the chosen job). Default is empty: behaviour unchanged.
- `masaar/engine/interview.py`, `masaar/engine/providers.py` — pass `focus_topics` from the interview config to the question picker.
- `app.py` — Career Hub page in the nav (opens first), banner and back button for hub-started interviews.
- `masaar/ui_text.py` — one more nav label.
- `tests/test_app.py` — the hub tests follow the new layout (see Route redesign); the fixture now selects the Interview page first (the app opens on the Career Hub).
- `requirements.txt` — scikit-learn, scipy, pandas (mlxtend for one test).
- `README.md`, `PROJECT_STATUS.md`, `docs/ARCHITECTURE.md`, `docs/COURSE_CONCEPT_MAPPING.md` — new sections.

## Route redesign (UI only)
- One light theme for the whole app ("Route": ink, warm paper, tangerine / saffron / violet / jade) instead of two clashing stylesheets. Tokens and widget skin: `masaar/theme.py`; the page CSS in `app.py` was re-skinned to match. Rules and rationale: `docs/DESIGN.md`.
- `masaar/career_ui.py` rewritten: route rail ("you are here"), profile strip with an editor, job list on a route line (click a job to open its detail), detail panel with plain-language reasons and the score breakdown, skill-gap cards with a 10-dot meter, claimed-vs-measured rows and a single next step after an interview. Arabic/RTL and phone layouts included.
- Bug fixed on the way: the CV and other hub inputs were forgotten after a visit to the Interview page (Streamlit drops widgets that are not drawn). `career_ui.keep_state` keeps them; test added.
- "Not for me" only hides a job from the list. The recommender has no dislike signal, and the page says so.
- Page-nav selectors match both Streamlit DOMs: 1.52 (`label[data-baseweb="radio"]`) and newer releases (`label[data-testid="stRadioOption"]`). With only one of them, the top bar showed dark text on a dark bar after `pip install -U streamlit`.
- Tests: 97 (was 92). Hub tests now cover selecting, hiding, family filter, show-all, gap-card interview, state surviving page changes.
- Web fonts (Bricolage Grotesque, Instrument Sans, Cairo) load from Google Fonts; offline the app falls back to system fonts.

## Not changed
`masaar.db`, trained weights, question bank, evaluator, resources.

## Read before the discussion
The bundled job postings are synthetic, every recommender number comes from simulated personas, and no human ratings of the grader exist yet. `docs/DISCUSSION_GUIDE.md` lists what to do about each before Wednesday.

## Readability + scroll motion (UI only)
- Text contrast: every text colour is now checked against its own background (`contrast`, `on_colour`, `readable` in `masaar/theme.py`); score numbers, formula labels, stage chips, step badges and slider values were fixed at the source. Audited in a browser on Streamlit 1.52.1 and 1.68, light and dark, desktop and phone, English and Arabic: nothing below 4.5:1 (the audit lists a few slider thumbs and a chart label as "hidden" false positives that pass).
- `masaar/fx.py` (new): scroll and page-change motion. Reading-progress route line with a moving dot, a dot grid that drifts slower than the content, a top bar that hides on scroll-down and returns on scroll-up, content that rises or drops in depending on the scroll direction, numbers that count up, the job list's route line that draws itself, and a staggered entrance plus a sweep when you switch page. It never hides content for good: with JavaScript off or `prefers-reduced-motion` on, the page is static and fully visible.
- The script is injected with `st.html(..., unsafe_allow_javascript=True)` (Streamlit 1.52+). Do not put HTML tags inside the JS string: Streamlit's sanitiser stops the script at the first one.
- Tests: still 97 (AppTest does not run JavaScript; motion was checked in a real browser, including that a rerun does not make revealed items flicker).

## Discussion folders (per course)
- `discussion_recommender/` (six parts) and `discussion_selected_topics/` (five parts): `README.md` (map, numbers to know, what was not done), `TEAM_SPLIT.md`, `QUESTIONS.md`, and `code/` with the course's code split into numbered parts.
- `code/` holds read-only copies built from the real source by `scripts/build_discussion_folders.py`; the app never imports them. `tests/test_discussion_folders.py` fails if a copy drifts from its source or a guide file is missing.
- Source files carry no comments or docstrings (course requirement); explanations live in the Markdown files. The copies in `code/` carry no header; each folder's `README.md` lists which source file every copy comes from.
