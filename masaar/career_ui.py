from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

from .engine import interview
from .question_bank import LEVELS, ROLES, TOPIC_LABELS
from .recsys import (AprioriRecommender, Catalog, ClusterRecommender, ContentRecommender, CoverageRecommender, HybridRecommender,
                     KnowledgeBasedRecommender, PopularityRecommender, UserProfile, catalog_stats, default_weights, load_jobs_csv, seed_jobs)
from .recsys.base import TAU
from .recsys.data import Job
from .recsys.loop import interview_plan, run_iteration, skill_gap, what_if
from .recsys.models import WEIGHTS_FILE
from .resources import load_resources, match_resources
from .theme import FAMILIES, INK, ROLE_FAMILY

BENCH = Path(__file__).resolve().parent.parent / "artifacts" / "recsys_benchmark.json"
SAMPLE_CV = ("Final-year AI Engineering student. Built dashboards in Power BI and Tableau, wrote SQL joins and window functions on PostgreSQL, "
             "cleaned data with pandas, ran A/B testing and regression analysis, and trained scikit-learn models for a course project.")
PART_COLORS = {"coverage": "#6B4EFF", "content": "#FF5A1F", "level": "#12A07A", "apriori": "#FFB400", "cluster": "#4CC3D6",
               "popularity": "#8A8E98", "cf": "#D0306B"}
PART_NAMES = {"coverage": ("Skill coverage", "تغطية المهارات"), "content": ("Text similarity", "تشابه النص"), "level": ("Level fit", "ملاءمة المستوى"),
              "apriori": ("Association rules", "قواعد الارتباط"), "cluster": ("Job family", "عائلة الوظيفة"), "popularity": ("Popularity", "الشيوع"),
              "cf": ("Collaborative", "التعاوني")}
OTHER_FAMILY = ("Other", "أخرى", "#C9C7BE", INK)
SHOWN = 6
BAR = round(TAU * 10)

L = {
    "kicker": ("CAREER HUB", "مركز المسار الوظيفي"),
    "h1": ("Find the job. Practise it. Watch your route move.", "اعثر على الوظيفة. تدرّب عليها. وراقب مسارك يتحرك."),
    "sub": ("Your skills point to jobs that fit. Pick one, take an interview focused on it, and the list re-orders around what you actually showed.",
            "مهاراتك تشير إلى وظائف تناسبك. اختر واحدة، وأجرِ مقابلة مركّزة عليها، فتُعاد القائمة بحسب ما أظهرته فعلاً."),
    "here": ("YOU ARE HERE", "أنت هنا"),
    "s1": ("Your skills", "مهاراتك"), "s1c": ("From your CV", "من سيرتك"),
    "s2": ("Matching jobs", "وظائف مناسبة"), "s2c": ("Ranked, with reasons", "مرتبة مع الأسباب"),
    "s3": ("Practise", "تدرّب"), "s3c": ("Interview for one job", "مقابلة لوظيفة واحدة"),
    "s4": ("Updated profile", "ملفك المحدّث"), "s4c": ("Your route re-ranks", "يُعاد ترتيب مسارك"),
    "again": ("↻ Repeat with the next job", "↻ كرّر مع الوظيفة التالية"),
    "synthetic": ("Demo catalogue: {n} synthetic postings generated for development. Upload a real postings CSV below for real recommendations.",
                  "كتالوج تجريبي: {n} إعلان مُولَّد اصطناعياً للتطوير. ارفع ملف CSV لإعلانات حقيقية للحصول على توصيات حقيقية."),
    "real": ("Catalogue: {n} postings from {src}.", "الكتالوج: {n} إعلان من {src}."),
    "upload": ("Real job postings (CSV with title and description columns)", "إعلانات وظائف حقيقية (CSV به عمودا العنوان والوصف)"),
    "upload_err": ("Could not read that file: {e}", "تعذّرت قراءة الملف: {e}"),
    "weights_note": ("The ranking weights were tuned on: {w}. Run `python -m masaar.recsys.evaluate --jobs your.csv --write-weights` to tune them on this catalogue.",
                     "أوزان الترتيب جرى ضبطها على: {w}. شغّل `python -m masaar.recsys.evaluate --jobs your.csv --write-weights` لضبطها على هذا الكتالوج."),
    "use_seed": ("Back to the demo catalogue", "العودة إلى الكتالوج التجريبي"),
    "profile": ("Your profile", "ملفك"),
    "no_skills": ("No skills recognised yet. Paste a CV or take an interview.", "لم يُتعرَّف على مهارات بعد. ألصق سيرتك أو أجرِ مقابلة."),
    "proven": ("interview {s}", "مقابلة {s}"),
    "more": ("+{n} more", "+{n} أخرى"),
    "edit": ("✎ Edit CV, level and method", "✎ عدّل السيرة والمستوى والطريقة"),
    "edit_close": ("Close editor", "أغلق المحرّر"),
    "cv": ("Paste your CV or list your skills", "ألصق سيرتك الذاتية أو اكتب مهاراتك"),
    "sample": ("Use a sample CV", "استخدم سيرة ذاتية نموذجية"),
    "level": ("Your level", "مستواك"),
    "role": ("Target role (optional hard filter)", "الوظيفة المستهدفة (فلتر اختياري)"),
    "where": ("Locations (remote jobs always pass)", "المواقع (الوظائف عن بُعد تظهر دائماً)"),
    "method": ("Recommendation method", "طريقة التوصية"),
    "diversity": ("Variety (MMR re-ranking)", "التنوع (إعادة ترتيب MMR)"),
    "cf_note": ("Collaborative filtering needs many users' saves, which a single demo user cannot provide, so it is evaluated offline with simulated users (see the benchmark).",
                "الترشيح التعاوني يحتاج حفظ عدد كبير من المستخدمين، وهذا غير متاح لمستخدم واحد، لذلك يُقيَّم بدون اتصال بمستخدمين مُحاكين (انظر الاختبار)."),
    "recs": ("Jobs on your route", "وظائف على مسارك"),
    "recs_note": ("Pick a job to see why it ranks where it does.", "اختر وظيفة لترى لماذا جاء ترتيبها هكذا."),
    "filter": ("Job family", "عائلة الوظيفة"),
    "filter_all": ("All", "الكل"),
    "match": ("match", "ملاءمة"),
    "lvl_ok": ("Level fits", "المستوى مناسب"),
    "lvl_up": ("A step up", "خطوة للأعلى"),
    "lvl_down": ("Below your level", "أدنى من مستواك"),
    "saved_pill": ("★ Saved", "★ محفوظة"),
    "show_all": ("Show all {n} jobs", "اعرض كل الوظائف ({n})"),
    "show_less": ("Show fewer", "اعرض أقل"),
    "hidden": ("{n} hidden", "{n} مخفية"),
    "unhide": ("Show hidden jobs again", "أظهر الوظائف المخفية"),
    "no_jobs": ("No jobs match your filters.", "لا توجد وظائف تطابق فلاترك."),
    "fewer": ("Only {n} jobs pass your filters; the rest are listed below them.", "{n} وظائف فقط تحقق فلاترك؛ الباقي أسفلها."),
    "rank": ("RANK #{n}", "الترتيب #{n}"),
    "d_why": ("Why this job", "لماذا هذه الوظيفة"),
    "why_cover": ("You cover {n} of {total} skill areas it asks for{names}.", "تغطي {n} من {total} مجالات مهارية تطلبها{names}."),
    "why_gap": ("Biggest gaps: {names}.", "أكبر الفجوات: {names}."),
    "why_gap_item": ("{t} (you {h}/10, bar {b}/10)", "{t} (أنت {h}/10، المطلوب {b}/10)"),
    "why_none": ("Nothing missing: you meet every skill area it lists.", "لا شيء ناقص: تستوفي كل مجال مهاري تذكره."),
    "lvl_ok_s": ("Your level matches ({lvl}).", "مستواك مناسب ({lvl})."),
    "lvl_up_s": ("A stretch: this is {job}, you are {you}.", "خطوة للأعلى: الوظيفة {job} وأنت {you}."),
    "lvl_dn_s": ("Below your level: this is {job}, you are {you}.", "أدنى من مستواك: الوظيفة {job} وأنت {you}."),
    "d_asks": ("What it asks for", "ما تطلبه"),
    "interview_me": ("Interview me for this job", "قابلني لهذه الوظيفة"),
    "focus_note": ("The interview will focus on: {t}", "ستركّز المقابلة على: {t}"),
    "save": ("Save", "حفظ"),
    "saved": ("Saved ✓", "تم الحفظ ✓"),
    "skip": ("Not for me", "ليست لي"),
    "skip_note": ("“Not for me” hides this job from your list. It does not change how other jobs are ranked.",
                  "«ليست لي» تُخفي هذه الوظيفة من قائمتك. ولا تغيّر ترتيب الوظائف الأخرى."),
    "score_how": ("How this score is made", "كيف حُسبت هذه النسبة"),
    "no_parts": ("This method gives a single score, so there is no breakdown.", "هذه الطريقة تعطي نسبة واحدة، لذلك لا يوجد تفصيل."),
    "gap": ("What to learn first", "ماذا تتعلّم أولاً"),
    "gap_note": ("Ranked by how much of your best-matching jobs it would unlock; higher-ranked jobs count more.",
                 "مرتبة بحسب ما تفتحه من أفضل الوظائف المناسبة لك؛ الوظائف الأعلى ترتيباً أثقل وزناً."),
    "gap_in": ("Missing in {n} of your top jobs", "ناقصة في {n} من أفضل وظائفك"),
    "gap_meter": ("You {h}/10 · bar {b}/10", "أنت {h}/10 · المطلوب {b}/10"),
    "practise_topic": ("Practise {t}", "تدرّب على {t}"),
    "whatif": ("If you reach {lvl:.1f} in {topic}: average fit of your top 10 goes {a:.0%} → {b:.0%}; {n} new job(s) enter the list.",
               "إذا وصلت إلى {lvl:.1f} في {topic}: متوسط ملاءمة أفضل 10 وظائف من {a:.0%} إلى {b:.0%}؛ ويدخل {n} وظيفة جديدة."),
    "study": ("Free resources", "مصادر مجانية"),
    "bundle": ("Skills employers usually ask for together with yours (association rules)", "مهارات يطلبها أصحاب العمل عادةً مع مهاراتك (قواعد الارتباط)"),
    "pending": ("You finished an interview for “{job}”. Add it to your profile to update the recommendations.",
                "أنهيت مقابلة لوظيفة «{job}». أضفها إلى ملفك لتحديث التوصيات."),
    "apply": ("Add this interview to my profile", "أضف هذه المقابلة إلى ملفي"),
    "loop": ("What the interview changed", "ما الذي غيّرته المقابلة"),
    "fit_line": ("Your fit for {job}: {a:.0%} → {b:.0%}", "ملاءمتك لوظيفة {job}: {a:.0%} ← {b:.0%}"),
    "dumb_t": ("What you claimed vs what you showed", "ما ادّعيته وما أظهرته"),
    "dumb_claim": ("What your CV claims", "ما تذكره السيرة"),
    "dumb_meas": ("What the interview measured", "ما قاسته المقابلة"),
    "d_up": ("above your CV", "أعلى من سيرتك"),
    "d_down": ("below your CV", "أدنى من سيرتك"),
    "d_same": ("matches your CV", "يطابق سيرتك"),
    "dumb_vals": ("{m} measured · {c} claimed", "{m} مقاس · {c} مذكور"),
    "reranked": ("Your jobs, re-ranked", "وظائفك بعد إعادة الترتيب"),
    "new": ("NEW", "جديدة"),
    "practised": ("★ you practised this", "★ تدرّبت عليها"),
    "next_kick": ("NEXT STEP", "الخطوة التالية"),
    "next_p": ("Missing in {n} of your top jobs. Practise it next.", "ناقصة في {n} من أفضل وظائفك. تدرّب عليها تالياً."),
    "next_none": ("No gaps left in your top jobs", "لا فجوات متبقية في أفضل وظائفك"),
    "close_sum": ("Close this summary", "أغلق الملخّص"),
    "evidence": ("How well does this work? (offline benchmark)", "ما مدى جودة هذا؟ (اختبار بدون اتصال)"),
    "ev_note": ("Simulated personas, role-and-level ground truth, synthetic catalogue: compare methods, do not read these as accuracy on real people. "
                "Details and the closed-loop experiment: docs/RECSYS_RESULTS.md.",
                "شخصيات مُحاكاة، والمرجع هو الدور والمستوى، والكتالوج اصطناعي: قارن الطرق ولا تعتبر الأرقام دقة على أشخاص حقيقيين. "
                "التفاصيل وتجربة الحلقة المغلقة في docs/RECSYS_RESULTS.md."),
    "no_bench": ("Run `python -m masaar.recsys.evaluate` to produce the benchmark.", "شغّل `python -m masaar.recsys.evaluate` لإنتاج الاختبار."),
    "banner": ("This interview is focused on the job you picked: {t}.", "هذه المقابلة مركّزة على الوظيفة التي اخترتها: {t}."),
    "back_hub": ("Back to the Career Hub to update my profile", "العودة إلى مركز المسار لتحديث ملفي"),
    "save_profile": ("Download my profile (JSON)", "نزّل ملفي (JSON)"),
    "select": ("Show details", "اعرض التفاصيل"),
}
METHODS = {
    "Hybrid (recommended)": ("hybrid", "Weighted blend of skill coverage, text similarity, level fit, association rules, job families and popularity."),
    "Popularity": ("popularity", "Same list for everyone: jobs asking for the most in-demand skills."),
    "Content-based (TF-IDF cosine)": ("content", "Your CV text against each posting's text."),
    "Skill coverage (knowledge-based)": ("coverage", "How much of the job's weighted requirements you already meet."),
    "Constraints + case-based distance": ("kb", "Hard filters (level, place, role), then weighted distance between your skills and the job's."),
    "Association rules (Apriori)": ("apriori", "Your skills plus the skills the rules infer from them, matched to postings."),
    "Job families (k-means)": ("cluster", "Which cluster of similar jobs your profile is closest to."),
}


KEEP = ("career_cv", "career_level", "career_role", "career_where", "career_method", "career_div", "career_filter")


def keep_state(ss) -> None:
    for k in KEEP:
        if k in ss:
            ss[k] = ss[k]


def family_of(job: Job) -> tuple[str, tuple]:
    key = ROLE_FAMILY.get(job.role)
    return (key, FAMILIES[key]) if key else ("other", OTHER_FAMILY)


def level_fit(job: Job, profile: UserProfile) -> str:
    gap = job.level_index - profile.level_index
    return "ok" if gap == 0 else "up" if gap > 0 else "down"


def render(ss, ui, esc, AR: bool, plot, provider, toolkit, store) -> None:
    def tx(key, **kw):
        s = L[key][1 if AR else 0]
        return s.format(**kw) if kw else s

    def topic_name(tp):
        from .i18n import TOPIC_AR
        return TOPIC_AR.get(tp, tp) if AR else TOPIC_LABELS.get(tp, tp)

    for k, v in (("career_cv", ""), ("career_level", "Junior"), ("career_role", None), ("career_where", []), ("career_evidence", {}),
                 ("career_liked", []), ("career_job", None), ("career_iter", None), ("career_applied", None), ("career_jobs_json", None),
                 ("career_src", "seed"), ("career_sel", None), ("career_dismissed", []), ("career_filter", "all"), ("career_more", False),
                 ("career_method", list(METHODS)[0]), ("career_div", 0.0)):
        ss.setdefault(k, v)
    ss.setdefault("career_edit_open", not ss.career_cv.strip())

    models, cat = _models(ss.career_src, ss.career_jobs_json)
    profile = current_profile(ss)
    method = ss.career_method if ss.career_method in METHODS else list(METHODS)[0]
    model = models[METHODS[method][0]]
    diversity = float(ss.career_div) if METHODS[method][0] == "hybrid" else 0.0
    dismissed = tuple(ss.career_dismissed)
    recs = (model.recommend(profile, k=10, exclude=dismissed, diversity=diversity) if isinstance(model, HybridRecommender)
            else model.recommend(profile, k=10, exclude=dismissed))

    job_id = ss.career_job
    pending = bool(job_id and ss.report and ss.sid != ss.career_applied and ss.iv and ss.iv.get("config", {}).get("focus_topics") is not None)
    in_progress = bool(job_id and ss.iv and not ss.report)
    ui(_header(tx, esc, profile, pending, in_progress, ss.career_iter is not None))

    if ss.career_src == "seed":
        ui(f'<div class="hub-demo">◌ {esc(tx("synthetic", n=len(cat)))}</div>')
    else:
        ui(f'<div class="hub-demo">{esc(tx("real", n=len(cat), src=ss.career_src))}</div>')
        try:
            tuned_on = json.loads(WEIGHTS_FILE.read_text()).get("source", "unknown")
        except (OSError, ValueError):
            tuned_on = "the built-in prior (no tuned file)"
        if "synthetic" in tuned_on or "prior" in tuned_on:
            ui(f'<div class="hub-demo">{esc(tx("weights_note", w=tuned_on))}</div>')
    _catalogue_upload(ss, tx, cat)

    if pending:
        job = cat.get(job_id)
        with st.container(key="hub_pending"):
            ui(f'<div class="hub-pending-t">{esc(tx("pending", job=job.title))}</div>')
            st.button(tx("apply"), type="primary", key="career_apply", on_click=_apply, args=(ss, models["hybrid"], profile, job_id))
    if ss.career_iter is not None:
        _render_iteration(ss, ui, esc, tx, topic_name, AR, (provider, toolkit, store))

    ui(_profile_strip(tx, esc, profile))
    st.button(tx("edit_close") if ss.career_edit_open else tx("edit"), key="career_edit_toggle",
              on_click=lambda: ss.__setitem__("career_edit_open", not ss.career_edit_open))
    with st.container(key="hub_editor"):
        _editor(ss, ui, esc, tx, cat)

    hide_editor = "" if ss.career_edit_open else "<style>.st-key-hub_editor{display:none!important}</style>"
    ui(f'{hide_editor}<div class="hub-sec">{esc(tx("recs"))}</div><div class="hub-sec-note">{esc(tx("recs_note"))}</div>')
    if profile.target_role or profile.locations:
        n_ok = int(KnowledgeBasedRecommender(cat).constraints_ok(profile).sum())
        if n_ok < 10:
            ui(f'<div class="hub-sec-note">{esc(tx("fewer", n=n_ok))}</div>')
    if profile.is_cold:
        ui(f'<div class="hub-sec-note">{esc(tx("no_skills"))}</div>')
    if not recs:
        ui(f'<div class="hub-sec-note">{esc(tx("no_jobs"))}</div>')
    else:
        _jobs_area(ss, ui, esc, tx, topic_name, AR, recs, profile, (provider, toolkit, store))

    gaps = skill_gap(recs, profile, top=3) if (recs and not profile.is_cold) else []
    if gaps:
        _gaps_area(ss, ui, esc, tx, topic_name, AR, recs, profile, gaps, models["hybrid"], (provider, toolkit, store))
    if not profile.is_cold:
        nxt = models["_rules"].next_skills(profile.skill_set(), 6)
        if nxt:
            ui(f'<div class="hub-sec-note" style="margin-top:1.4rem"><b>{esc(tx("bundle"))}</b></div>'
               '<div class="rtags" style="margin:0 0 1rem">' + " ".join(f'<span class="pill have">{esc(s)} · {c:.0%}</span>' for s, c in nxt) + "</div>")

    st.download_button(tx("save_profile"), json.dumps(profile.to_dict(), indent=1), "masaar_profile.json", "application/json")
    _evidence(ui, esc, tx)


def _header(tx, esc, profile: UserProfile, pending: bool, in_progress: bool, applied: bool) -> str:
    cur = 1 if profile.is_cold else 4 if (pending or applied) else 3 if in_progress else 2
    items = []
    for n in range(1, 5):
        cls = "done" if n < cur else "cur" if n == cur else ""
        here = f'<span>{esc(tx("here"))}</span>' if n == cur else ""
        items.append(f'<li class="{cls}"><div class="here">{here}</div><div class="dl"><span class="dot">{n}</span><span class="ln"></span></div>'
                     f'<div class="lbl">{esc(tx(f"s{n}"))}</div><div class="cap">{esc(tx(f"s{n}c"))}</div></li>')
    items.append(f'<li class="loop"><div class="here"></div><div class="dl"><span class="reloop">{esc(tx("again"))}</span></div></li>')
    return (f'<section class="hub-route"><div class="hub-kicker">{esc(tx("kicker"))}</div><h1 class="hub-h1">{esc(tx("h1"))}</h1>'
            f'<p class="hub-sub">{esc(tx("sub"))}</p><ul class="hub-rail">{"".join(items)}</ul></section>')


def _profile_strip(tx, esc, profile: UserProfile) -> str:
    chips = []
    for t, ev in sorted(profile.evidence.items(), key=lambda kv: -kv[1].get("score", 0))[:4]:
        tag = tx("proven", s=format(ev.get("score", 0), ".0f"))
        chips.append(f'<span class="hub-skill ok">{esc(TOPIC_LABELS.get(t, t))} <small>{esc(tag)}</small></span>')
    skills = sorted(profile.skill_set())
    for s in skills[:8]:
        chips.append(f'<span class="hub-skill">{esc(s)}</span>')
    if len(skills) > 8:
        chips.append(f'<span class="hub-skill more">{esc(tx("more", n=len(skills) - 8))}</span>')
    body = "".join(chips) if chips else f'<span class="fine">{esc(tx("no_skills"))}</span>'
    return (f'<div class="hub-profile"><b class="t">{esc(tx("profile"))}</b><span class="hub-lvl">{esc(profile.level)}</span>{body}</div>')


def _catalogue_upload(ss, tx, cat: Catalog) -> None:
    with st.expander(tx("upload")):
        up = st.file_uploader(tx("upload"), type="csv", label_visibility="collapsed", key="career_upload")
        if up is not None and ss.career_src != f"upload:{up.name}":
            try:
                with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as f:
                    f.write(up.getvalue())
                jobs = load_jobs_csv(f.name, limit=5000)
                if not jobs:
                    raise ValueError("no postings with recognisable skills")
                for j in jobs:
                    j.source = f"csv:{up.name}"
                ss.career_jobs_json, ss.career_src = json.dumps([j.model_dump() for j in jobs]), f"upload:{up.name}"
                ss.career_dismissed, ss.career_sel = [], None
                st.rerun()
            except Exception as e:
                st.error(tx("upload_err", e=str(e)[:200]))
        if ss.career_src != "seed" and st.button(tx("use_seed")):
            ss.career_src, ss.career_jobs_json = "seed", None
            ss.career_dismissed, ss.career_sel = [], None
            st.rerun()
        if ss.career_src != "seed":
            st.json({k: v for k, v in catalog_stats(cat.jobs).items() if k in ("jobs", "avg_skills_per_job", "jobs_per_role", "jobs_per_level")})


def _editor(ss, ui, esc, tx, cat: Catalog) -> None:
    left, right = st.columns([1.15, 1], gap="large")
    with left:
        st.text_area(tx("cv"), key="career_cv", height=150)
        st.button(tx("sample"), key="career_sample", on_click=_use_sample, args=(ss,))
        a, b = st.columns(2)
        a.radio(tx("level"), LEVELS, key="career_level", horizontal=True)
        b.selectbox(tx("role"), [None, *ROLES], key="career_role", format_func=lambda r: "—" if r is None else r)
        st.multiselect(tx("where"), sorted({j.location for j in cat.jobs if not j.remote}), key="career_where")
    with right:
        method = st.selectbox(tx("method"), list(METHODS), key="career_method")
        ui(f'<div class="fine">{esc(METHODS[method][1])}</div>')
        if METHODS[method][0] == "hybrid":
            st.slider(tx("diversity"), 0.0, 0.6, step=0.1, key="career_div")
        ui(f'<div class="fine">{esc(tx("cf_note"))}</div>')


def _jobs_area(ss, ui, esc, tx, topic_name, AR, recs, profile: UserProfile, services) -> None:
    present = [k for k in (*FAMILIES, "other") if any(family_of(r.job)[0] == k for r in recs)]
    options = ["all", *present]
    if ss.career_filter not in options:
        ss.career_filter = "all"
    fam_name = lambda k: tx("filter_all") if k == "all" else (FAMILIES.get(k) or OTHER_FAMILY)[1 if AR else 0]
    if len(present) > 1:
        with st.container(key="hub_filter"):
            st.radio(tx("filter"), options, key="career_filter", horizontal=True, format_func=fam_name, label_visibility="collapsed")
        ui('<div class="hub-legend">' + "".join(
            f'<span><i style="background:{(FAMILIES.get(k) or OTHER_FAMILY)[2]}"></i>{esc(fam_name(k))}</span>' for k in present) + "</div>")
    visible = [r for r in recs if ss.career_filter == "all" or family_of(r.job)[0] == ss.career_filter]
    shown = visible if ss.career_more else visible[:SHOWN]
    if ss.career_sel not in {r.job.id for r in visible}:
        ss.career_sel = visible[0].job.id if visible else None
    sel = next((r for r in visible if r.job.id == ss.career_sel), None)

    if ss.pop("career_scroll", False):
        st.html("<script>(function(){var e=document.querySelector('.st-key-hub_detail');"
                "if(e&&window.innerWidth<=900){e.scrollIntoView({behavior:'smooth',block:'start'});}})();</script>", unsafe_allow_javascript=True)
    with st.container(key="hub_cols"):
        list_col, detail_col = st.columns([1.15, 1], gap="large")
        with list_col:
            with st.container(key="hub_list"):
                for r in shown:
                    _job_row(ss, ui, esc, tx, topic_name, r, profile, selected=r.job.id == ss.career_sel)
            if len(visible) > SHOWN:
                st.button(tx("show_less") if ss.career_more else tx("show_all", n=len(visible)), key="career_more_btn",
                          on_click=lambda: ss.__setitem__("career_more", not ss.career_more))
            if ss.career_dismissed:
                st.button(f'{tx("unhide")} ({tx("hidden", n=len(ss.career_dismissed))})', key="career_unhide",
                          on_click=lambda: ss.__setitem__("career_dismissed", []))
        with detail_col:
            if sel is not None:
                _job_detail(ss, ui, esc, tx, topic_name, AR, sel, profile, services)


def _pick(ss, job_id: str) -> None:
    ss.career_sel, ss.career_scroll = job_id, True


def _job_row(ss, ui, esc, tx, topic_name, r, profile: UserProfile, selected: bool) -> None:
    j = r.job
    _, (_, _, fill, fg) = family_of(j)
    lv = level_fit(j, profile)
    tags = [f'<span class="pill {"fit" if lv == "ok" else "step"}">{esc(tx("lvl_" + lv))}</span>']
    tags += [f'<span class="pill have">✓ {esc(topic_name(t))}</span>' for t in r.matched[:2]]
    tags += [f'<span class="pill gap">+ {esc(topic_name(t))}</span>' for t in r.missing[:2]]
    if j.id in ss.career_liked:
        tags.append(f'<span class="pill new">{esc(tx("saved_pill"))}</span>')
    with st.container(key=f"hub_row_{j.id}"):
        ui(f'<div class="hub-row{" sel" if selected else ""}"><div class="rdot" style="background:{fill};color:{fg}">{r.rank}</div>'
           f'<div class="rcard"><div class="rtop"><div><div class="rt">{esc(j.title)}</div>'
           f'<div class="rm"><bdi>{esc(j.company)} · {esc(j.location)} · {esc(j.level)}</bdi></div></div>'
           f'<div class="rs"><b>{round(100 * r.score)}</b><em>%</em><small>{esc(tx("match"))}</small></div></div>'
           f'<div class="rtags">{"".join(tags)}</div></div></div>')
        st.button(f'{tx("select")}: {j.title}', key=f"career_pick_{j.id}", on_click=_pick, args=(ss, j.id))


def _why_lines(tx, topic_name, r, profile: UserProfile) -> list[tuple[str, str, str]]:
    j, prof = r.job, profile.proficiency()
    names = ""
    if r.matched:
        shown = []
        for t in r.matched[:4]:
            ev = profile.evidence.get(t)
            shown.append(f"{topic_name(t)} ({tx('proven', s=format(ev['score'], '.0f'))})" if ev else topic_name(t))
        names = ": " + ", ".join(shown)
    rows = [("✓" if r.matched else "–", "#DDF3EA" if r.matched else "#ECEBE6", tx("why_cover", n=len(r.matched), total=len(j.requirements), names=names))]
    if r.missing:
        items = ", ".join(tx("why_gap_item", t=topic_name(t), h=round(10 * prof.get(t, 0.0)), b=BAR) for t in r.missing[:2])
        rows.append(("+", "#FFE6DC", tx("why_gap", names=items)))
    elif j.requirements:
        rows.append(("✓", "#DDF3EA", tx("why_none")))
    lv = level_fit(j, profile)
    key = {"ok": "lvl_ok_s", "up": "lvl_up_s", "down": "lvl_dn_s"}[lv]
    rows.append(("✓" if lv == "ok" else "↑" if lv == "up" else "↓", "#DDF3EA" if lv == "ok" else "#FFE6DC" if lv == "up" else "#ECEBE6",
                 tx(key, lvl=profile.level, job=j.level, you=profile.level)))
    return rows


def _parts_html(tx, esc, AR: bool, r) -> str:
    parts = {k: v for k, v in r.parts.items() if v > 0}
    total = sum(parts.values())
    if not parts or total <= 0:
        return f'<div class="fine">{esc(tx("no_parts"))}</div>'
    bar = "".join(f'<span style="display:inline-block;height:12px;width:{100 * v / total:.1f}%;background:{PART_COLORS.get(k, "#8A8E98")}"></span>' for k, v in parts.items())
    legend = "".join(
        f'<span><i style="background:{PART_COLORS.get(k, "#8A8E98")}"></i>{esc(PART_NAMES.get(k, (k, k))[1 if AR else 0])} {100 * v / total:.0f}%</span>'
        for k, v in sorted(parts.items(), key=lambda kv: -kv[1]))
    return (f'<div style="display:flex;width:100%;border:1.5px solid {INK};border-radius:999px;overflow:hidden;background:#fff;direction:ltr">{bar}</div>'
            f'<div class="hub-legend" style="margin-top:.6rem">{legend}</div>')


def _job_detail(ss, ui, esc, tx, topic_name, AR, r, profile: UserProfile, services) -> None:
    j = r.job
    _, (fam_en, fam_ar, fill, fg) = family_of(j)
    why = "".join(f'<li><span class="mk" style="background:{bg}">{mk}</span><span>{esc(s)}</span></li>' for mk, bg, s in _why_lines(tx, topic_name, r, profile))
    have = "".join(f'<span class="pill have">✓ {esc(topic_name(t))}</span>' for t in r.matched[:6])
    miss = "".join(f'<span class="pill gap">+ {esc(topic_name(t))}</span>' for t in r.missing[:6])
    focus = interview_plan(profile, j, 6)
    with st.container(key="hub_detail"):
        ui(f'<div class="hub-detail"><div class="dh"><span class="fam" style="background:{fill};color:{fg}">{esc(fam_ar if AR else fam_en)}</span>'
           f'<span class="rk">{esc(tx("rank", n=r.rank))}</span></div>'
           f'<h2>{esc(j.title)}</h2><div class="dm"><bdi>{esc(j.company)} · {esc(j.location)} · {esc(j.level)}</bdi> · <b>{round(100 * r.score)}% {esc(tx("match"))}</b></div>'
           f'<h3>{esc(tx("d_why"))}</h3><ul class="hub-why">{why}</ul>'
           f'<h3>{esc(tx("d_asks"))}</h3><div class="rtags" style="margin:0 0 .8rem">{have}{miss}</div></div>')
        st.button(tx("interview_me"), key=f"career_iv_{j.id}", type="primary", width="stretch",
                  on_click=_start_interview, args=(ss, j, focus, *services))
        ui(f'<div class="hub-cta-note">{esc(tx("focus_note", t=", ".join(topic_name(t) for t in focus[:3])))}</div>')
        c1, c2 = st.columns(2)
        saved = j.id in ss.career_liked
        if c1.button(tx("saved") if saved else tx("save"), key=f"career_save_{j.id}", disabled=saved, width="stretch"):
            ss.career_liked = [*ss.career_liked, j.id]
            st.rerun()
        c2.button(tx("skip"), key=f"career_skip_{j.id}", width="stretch", on_click=_dismiss, args=(ss, j.id))
        ui(f'<div class="hub-cta-note">{esc(tx("skip_note"))}</div>')
        with st.expander(tx("score_how")):
            ui(_parts_html(tx, esc, AR, r))


def _use_sample(ss) -> None:
    ss.career_cv, ss.career_edit_open = SAMPLE_CV, False


def _dismiss(ss, job_id: str) -> None:
    ss.career_dismissed = [*ss.career_dismissed, job_id]
    ss.career_sel = None


def _dots(have: float) -> str:
    n = max(0, min(10, round(10 * have)))
    return "".join(f'<i class="{"on" if i < n else ""}{" bar" if i == BAR - 1 else ""}"></i>' for i in range(10))


def _gaps_area(ss, ui, esc, tx, topic_name, AR, recs, profile: UserProfile, gaps: list[dict], hybrid, services) -> None:
    ui(f'<div class="hub-sec">{esc(tx("gap"))}</div><div class="hub-sec-note">{esc(tx("gap_note"))}</div>')
    resources = load_resources()
    with st.container(key="hub_gaps"):
        cols = st.columns(len(gaps), gap="medium")
        for col, g in zip(cols, gaps):
            t = g["topic"]
            h = round(10 * g["have"])
            w = what_if(hybrid, profile, t, 0.7)
            res = match_resources(resources, [t], profile.level, "ar" if AR else "en", limit=1)
            link = (f'<div class="fine" style="margin:6px 0 2px">{esc(tx("study"))}: <a href="{esc(str(res[0].url))}" target="_blank" rel="noopener noreferrer">'
                    f'{esc(res[0].title)}</a> · {esc(res[0].provider)} · {res[0].est_hours:g}h</div>') if res else ""
            with col, st.container(key=f"hub_gap_{t}"):
                ui(f'<div class="hub-gap"><div class="gn">{esc(topic_name(t))}</div>'
                   f'<div class="gnote">{esc(tx("gap_in", n=g["jobs"]))}</div>'
                   f'<div class="hub-dots" role="img" aria-label="{esc(tx("gap_meter", h=h, b=BAR))}">{_dots(g["have"])}</div>'
                   f'<div class="gnote"><b>{esc(tx("gap_meter", h=h, b=BAR))}</b></div>'
                   f'<div class="gnote">{esc(tx("whatif", lvl=0.7, topic=topic_name(t), a=w["coverage_before"], b=w["coverage_after"], n=len(w["new_jobs"])))}</div>{link}</div>')
                job = next((r.job for r in recs if t in r.missing), recs[0].job)
                focus = [t, *[x for x in interview_plan(profile, job, 6) if x != t]][:6]
                st.button(tx("practise_topic", t=topic_name(t)), key=f"career_gap_{t}", width="stretch", on_click=_start_interview, args=(ss, job, focus, *services))


def _render_iteration(ss, ui, esc, tx, topic_name, AR, services) -> None:
    res = ss.career_iter
    prof = res.profile_after
    ui(f'<div class="hub-sec" style="margin-top:1.2rem">{esc(tx("loop"))}</div>')
    if res.chosen is not None and res.chosen_fit_before is not None:
        title = "\u2068" + res.chosen.title + "\u2069"
        ui(f'<div class="hub-sec-note"><b>{esc(tx("fit_line", job=title, a=res.chosen_fit_before, b=res.chosen_fit_after))}</b></div>')

    dumb = []
    for t in sorted((t for t in res.topic_changes if t in prof.evidence),
                    key=lambda t: -abs(prof.evidence[t]["score"] / 100 - prof.declared.get(t, 0.0)))[:6]:
        claimed, measured = prof.declared.get(t, 0.0), prof.evidence[t]["score"] / 100
        c, m = 100 * max(0.0, min(1.0, claimed)), 100 * max(0.0, min(1.0, measured))
        d = measured - claimed
        kind, colour, seg = ("d_up", "#0B6B4E", "up") if d >= 0.05 else ("d_down", "#B93A0A", "down") if d <= -0.05 else ("d_same", "#3D424D", "same")
        dumb.append(f'<div class="dumb"><div class="dtop"><b>{esc(topic_name(t))}</b><span style="color:{colour}">{esc(tx(kind))}</span></div>'
                    f'<div class="track" role="img" aria-label="{esc(tx("dumb_vals", m=f"{m:.0f}", c=f"{c:.0f}"))}"><div class="base"></div>'
                    f'<div class="seg {seg}" style="left:{min(c, m):.1f}%;width:{abs(m - c):.1f}%"></div><div class="c" style="left:{c:.1f}%"></div>'
                    f'<div class="m" style="left:{m:.1f}%"></div></div>'
                    f'<div class="fine" style="margin:2px 0 0">{esc(tx("dumb_vals", m=f"{m:.0f}", c=f"{c:.0f}"))}</div></div>')

    rb = {r.job.id: r.rank for r in res.before}
    moves = []
    for r in res.after[:6]:
        _, (_, _, fill, fg) = family_of(r.job)
        before = rb.get(r.job.id)
        if before is None:
            badge = f'<span class="pill new">{esc(tx("new"))}</span>'
        elif before > r.rank:
            badge = f'<span class="pill up">▲ {before - r.rank}</span>'
        elif before < r.rank:
            badge = f'<span class="pill down">▼ {r.rank - before}</span>'
        else:
            badge = '<span class="pill same">–</span>'
        mine = f' · <em class="pr">{esc(tx("practised"))}</em>' if res.chosen is not None and r.job.id == res.chosen.id else ""
        moves.append(f'<div class="hub-move"><span class="mn" style="background:{fill};color:{fg}">{r.rank}</span>'
                     f'<div class="mt"><b>{esc(r.job.title)}</b><span><bdi>{esc(r.job.company)}</bdi> · {round(100 * r.score)}% {esc(tx("match"))}{mine}</span></div>{badge}</div>')

    with st.container(key="hub_after"):
        left, right = st.columns([1.35, 1], gap="large")
        with left:
            if dumb:
                ui(f'<div class="hub-card"><h3>{esc(tx("dumb_t"))}</h3>{"".join(dumb)}'
                   f'<div class="dumb-legend"><span><i style="background:#fff"></i>{esc(tx("dumb_claim"))}</span>'
                   f'<span><i style="background:#15171C"></i>{esc(tx("dumb_meas"))}</span></div></div>')
            ui(f'<div class="hub-card"><h3>{esc(tx("reranked"))}</h3>{"".join(moves)}</div>')
        with right:
            nxt = skill_gap(res.after, prof, top=1)
            with st.container(key="hub_next"):
                if nxt:
                    g = nxt[0]
                    ui(f'<div class="hub-next"><span class="kick">{esc(tx("next_kick"))}</span><div class="big">{esc(topic_name(g["topic"]))}</div>'
                       f'<p>{esc(tx("next_p", n=g["jobs"]))}</p></div>')
                    job = next((r.job for r in res.after if g["topic"] in r.missing), res.after[0].job)
                    focus = [g["topic"], *[x for x in interview_plan(prof, job, 6) if x != g["topic"]]][:6]
                    st.button(tx("practise_topic", t=topic_name(g["topic"])), key="career_next_practise", type="primary", width="stretch",
                              on_click=_start_interview, args=(ss, job, focus, *services))
                else:
                    ui(f'<div class="hub-next"><span class="kick">{esc(tx("next_kick"))}</span><div class="big">{esc(tx("next_none"))}</div></div>')
                st.button(tx("close_sum"), key="career_close_iter", width="stretch", on_click=lambda: ss.__setitem__("career_iter", None))


def _evidence(ui, esc, tx) -> None:
    with st.expander(tx("evidence")):
        ui(f'<div class="note">{esc(tx("ev_note"))}</div>')
        if not BENCH.exists():
            ui(f'<div class="fine">{esc(tx("no_bench"))}</div>')
            return
        data = json.loads(BENCH.read_text())
        meta = data["meta"]
        ui(f'<div class="fine">{esc(meta["source"])} · {meta["n_personas"]} personas · seed {meta["seed"]}</div>')
        rows = [{"model": m, "NDCG@10": f"{v['ndcg'][0]:.3f}", "95% CI": f"[{v['ndcg'][1]:.3f}, {v['ndcg'][2]:.3f}]",
                 "Precision@10": f"{v['precision'][0]:.3f}", "HitRate@10": f"{v['hit'][0]:.3f}"} for m, v in data["main"]["cv"].items()]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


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


def focus_banner(ss, ui, esc, AR: bool, topic_name=None) -> None:
    focus = (ss.iv or {}).get("config", {}).get("focus_topics")
    if focus:
        names = ", ".join(TOPIC_LABELS.get(t, t) for t in focus)
        ui(f'<div class="note">{esc(L["banner"][1 if AR else 0].format(t=names))}</div>')


def hub_button(ss, AR: bool) -> None:
    if (ss.iv or {}).get("config", {}).get("focus_topics") is not None:
        st.button(L["back_hub"][1 if AR else 0], key="career_back", type="primary", on_click=lambda: ss.__setitem__("page", 3))
