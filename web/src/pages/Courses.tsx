import { useCallback, useEffect, useMemo, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { api, type CourseRec, type CoursesResponse, type Reason } from "../api";
import { useStore } from "../store";
import { ErrorNote, LevelLine, PageHead, Pips, Spinner, useToast } from "../components/ui";

const BAND_KEYS = ["Beginner", "Intermediate", "Advanced"];

export default function Courses() {
  const { t, profile, setProfile, hasProfile, topic, meta, role } = useStore();
  const nav = useNavigate();
  const [data, setData] = useState<CoursesResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [focus, setFocus] = useState<string | null>(null);
  const [allTopics, setAllTopics] = useState(false);
  const [toast, say] = useToast();

  const load = useCallback(() => {
    setError(null);
    api.courses(profile, focus).then(setData).catch((e: Error) => setError(e.message));
  }, [profile, focus, meta]);
  useEffect(load, [load]);

  const bands = BAND_KEYS.map((b) => t(b));

  const ordered = useMemo(() => {
    if (!data) return [];
    return Object.values(data.levels)
      .filter((l) => meta?.topics.find((x) => x.value === l.topic)?.tech)
      .sort((a, b) => (data.need[b.topic] ?? 0) - (data.need[a.topic] ?? 0));
  }, [data, meta]);
  const shownLevels = allTopics ? ordered : ordered.filter((l) => (data?.need[l.topic] ?? 0) > 0.05).slice(0, 6);

  if (!hasProfile) {
    return (
      <div className="wrap">
        <PageHead title={t("c_title")} lede={t("c_lede")} />
        <div className="empty">
          <p>{t("c_empty")}</p>
          <Link className="btn btn-primary" to="/profile">{t("c_empty_cta")}</Link>
        </div>
      </div>
    );
  }

  const feedback = async (rec: CourseRec, verdict: "too_easy" | "just_right" | "too_hard") => {
    try {
      const r = await api.courseFeedback(profile, rec.id, verdict);
      setProfile((p) => ({ ...p, self_rated: r.self_rated }));
      say(r.changed.length ? t("c_moved", { list: r.changed.map((c) => `${topic(c.topic)}: ${t(c.before)} → ${t(c.after)}`).join(", ") }) : t("c_kept"));
    } catch (e) {
      say((e as Error).message);
    }
  };
  const markDone = (rec: CourseRec) => {
    setProfile((p) => ({ ...p, done_courses: [...new Set([...p.done_courses, rec.id])] }));
    say(t("c_done_toast"));
  };

  const target = data?.based_on.target_role ? role(data.based_on.target_role) : t("c_map_note_jobs");

  return (
    <div className="wrap courses">
      <PageHead title={t("c_title")} lede={t("c_lede")} />
      {error ? <ErrorNote message={error} onRetry={load} /> : null}
      {!data && !error ? <Spinner label={t("loading")} /> : null}
      {data ? (
        <>
          <section className="level-map" aria-labelledby="lm-h">
            <div className="section-head">
              <h2 id="lm-h">{t("c_map")}</h2>
              <p className="muted">{t("c_map_note", { target })}</p>
            </div>
            <ul className="lm-list">
              {shownLevels.map((l) => (
                <li key={l.topic} className={focus === l.topic ? "is-focus" : ""}>
                  <div className="lm-name">
                    <b>{topic(l.topic)}</b>
                    <span className={"src src-" + l.source.replace("+", "-")}>{t("src_" + l.source)}</span>
                  </div>
                  <LevelLine p={l.proficiency} band={l.band} labels={bands} />
                  <button type="button" className="btn btn-chip" aria-pressed={focus === l.topic} onClick={() => setFocus(focus === l.topic ? null : l.topic)}>
                    {focus === l.topic ? t("c_focus_off") : t("c_focus")}
                  </button>
                </li>
              ))}
            </ul>
            <button type="button" className="btn btn-link" onClick={() => setAllTopics(!allTopics)}>{allTopics ? t("c_show_less") : t("c_show_all")}</button>
          </section>

          <section className="recs" aria-labelledby="rc-h">
            <div className="section-head">
              <h2 id="rc-h">{focus ? t("c_focus_on", { t: topic(focus) }) : t("c_recs")}</h2>
              <p className="muted">{t("c_recs_note")}</p>
            </div>
            <ol className="course-list">
              {data.recommendations.map((r) => (
                <CourseCard key={r.id} rec={r} onFeedback={feedback} onDone={markDone} />
              ))}
            </ol>
          </section>

          {Object.keys(data.paths).length ? (
            <section className="paths" aria-labelledby="pa-h">
              <div className="section-head">
                <h2 id="pa-h">{t("c_paths")}</h2>
                <p className="muted">{t("c_paths_note")}</p>
              </div>
              <div className="path-grid">
                {Object.entries(data.paths).map(([tp, steps]) => (
                  <article key={tp} className="path">
                    <h3>{topic(tp)}</h3>
                    <ol>
                      {steps.map((s) => (
                        <li key={s.band} className={"ps ps-" + s.status}>
                          <span className="ps-dot" aria-hidden />
                          <div>
                            <span className="ps-band">{t(s.band_name)} <em>{t("st_" + s.status)}</em></span>
                            {s.course ? (
                              <a href={s.course.url} target="_blank" rel="noreferrer" lang="en">{s.course.title}</a>
                            ) : (
                              <span className="muted">{t("c_none_at")}</span>
                            )}
                          </div>
                        </li>
                      ))}
                    </ol>
                    <button
                      type="button"
                      className="btn btn-link"
                      onClick={() => nav("/interview", { state: { focus: [tp], role: profile.target_role } })}
                    >
                      {t("c_practise", { t: topic(tp) })}
                    </button>
                  </article>
                ))}
              </div>
            </section>
          ) : null}
        </>
      ) : null}
      {toast}
    </div>
  );
}

function CourseCard({ rec, onFeedback, onDone }: { rec: CourseRec; onFeedback: (r: CourseRec, v: "too_easy" | "just_right" | "too_hard") => void; onDone: (r: CourseRec) => void }) {
  const { t, topic } = useStore();
  const c = rec.course;
  const bandIdx = BAND_KEYS.indexOf(c.band);
  const fmt = t("fmt_" + c.format);
  return (
    <li className="course">
      <div className="course-top">
        <span className="course-rank" aria-hidden>{rec.rank}</span>
        <div className="course-title">
          <h3><a href={c.url} target="_blank" rel="noreferrer" lang={c.language}>{c.title}</a></h3>
          <p className="course-meta">
            <span lang="en">{c.provider}</span>
            <span>{fmt}</span>
            <span>{Math.round(c.est_hours)} h</span>
            {c.free ? <span>{t("free")}</span> : null}
            {c.language === "ar" ? <span className="tag tag-ar">{t("c_arabic")}</span> : null}
          </p>
        </div>
        {bandIdx >= 0 ? <Pips band={bandIdx} label={t(c.band)} /> : <span className="pips pips-open">{t("All levels")}</span>}
      </div>
      <ul className="why">
        {rec.reasons.map((r, i) => <li key={i}>{reasonText(r, t, topic)}</li>)}
      </ul>
      <div className="course-actions">
        <a className="btn btn-primary btn-small" href={c.url} target="_blank" rel="noreferrer">{t("c_open")}</a>
        <div className="fb" role="group" aria-label={t("c_how")}>
          <span className="fb-label">{t("c_how")}</span>
          <button type="button" className="btn btn-chip" onClick={() => onFeedback(rec, "too_easy")}>{t("c_easy")}</button>
          <button type="button" className="btn btn-chip" onClick={() => onFeedback(rec, "just_right")}>{t("c_right")}</button>
          <button type="button" className="btn btn-chip" onClick={() => onFeedback(rec, "too_hard")}>{t("c_hard")}</button>
          <button type="button" className="btn btn-chip btn-done" onClick={() => onDone(rec)}>{t("c_done")}</button>
        </div>
      </div>
    </li>
  );
}

function reasonText(r: Reason, t: (k: string, v?: Record<string, string | number>) => string, topic: (x: string) => string): string {
  switch (r.kind) {
    case "need":
      return t(r.importance > 0.45 ? "c_need" : "c_need_low", { t: topic(r.topic) });
    case "level":
      return t("fit_" + r.fit, { you: t(r.you).toLowerCase(), course: t(r.course).toLowerCase() });
    case "time":
      return t("c_time", { h: Math.round(r.hours), w: Math.max(1, Math.round(r.weeks)), wh: r.weekly_hours });
    case "also":
      return t("c_also", { t: r.topics.map(topic).join(", ") });
    case "language":
      return t("c_arabic");
  }
}
