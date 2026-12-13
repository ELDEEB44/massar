import { useEffect, useMemo, useState } from "react";
import { useNavigate } from "react-router-dom";
import { useStore } from "../store";
import { PageHead } from "../components/ui";

interface Analysis {
  skills: string[];
}

const RATINGS = ["r0", "r1", "r2", "r3"] as const;

export default function ProfilePage() {
  const { t, meta, profile, setProfile, resetProfile, role, level, topic } = useStore();
  const nav = useNavigate();
  const [draft, setDraft] = useState(profile);
  const [skills, setSkills] = useState<string[]>([]);
  const [confirmReset, setConfirmReset] = useState(false);

  useEffect(() => setDraft(profile), [profile]);

  useEffect(() => {
    const id = window.setTimeout(() => {
      fetch("/api/profile/analyze", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(draft) })
        .then((r) => (r.ok ? r.json() : { skills: [] }))
        .then((a: Analysis) => setSkills(a.skills))
        .catch(() => setSkills([]));
    }, 350);
    return () => window.clearTimeout(id);
  }, [draft.cv_text]); // eslint-disable-line react-hooks/exhaustive-deps

  const topics = useMemo(() => (meta?.topics ?? []).filter((x) => x.tech), [meta]);
  const roleTopics = useMemo(() => {
    const core: Record<string, string[]> = {
      "Data Analyst": ["sql", "data_viz", "statistics", "business"],
      "Data Scientist": ["ml", "statistics", "sql", "deep_learning"],
      "AI Engineer": ["llm", "deep_learning", "backend", "mlops"],
      "Machine Learning Engineer": ["ml", "mlops", "algorithms", "deep_learning"],
      "Software Engineer": ["algorithms", "testing", "system_design", "backend"],
      "Backend Developer": ["backend", "sql", "system_design", "testing"],
      "Frontend Developer": ["frontend", "testing", "algorithms", "backend"],
      "Business Analyst": ["business", "sql", "data_viz", "statistics"],
    };
    return draft.target_role ? core[draft.target_role] ?? [] : [];
  }, [draft.target_role]);
  const orderedTopics = useMemo(
    () => [...topics].sort((a, b) => (roleTopics.includes(b.value) ? 1 : 0) - (roleTopics.includes(a.value) ? 1 : 0)),
    [topics, roleTopics],
  );

  const save = () => {
    setProfile(draft);
    nav("/courses");
  };
  const rate = (tp: string, v: number | null) =>
    setDraft((d) => {
      const next = { ...d.self_rated };
      if (v === null) delete next[tp];
      else next[tp] = v;
      return { ...d, self_rated: next };
    });

  if (!meta) return <div className="wrap"><p className="muted">{t("loading")}</p></div>;

  return (
    <div className="wrap profile">
      <PageHead title={t("p_title")} lede={t("p_lede")} />
      <form
        className="profile-form"
        onSubmit={(e) => {
          e.preventDefault();
          save();
        }}
      >
        <div className="field-row">
          <label className="field">
            <span>{t("p_name")}</span>
            <input value={draft.name} onChange={(e) => setDraft({ ...draft, name: e.target.value })} autoComplete="given-name" />
          </label>
          <label className="field">
            <span>{t("p_role")}</span>
            <select value={draft.target_role ?? ""} onChange={(e) => setDraft({ ...draft, target_role: e.target.value || null })}>
              <option value="">{t("p_role_any")}</option>
              {meta.roles.map((r) => (
                <option key={r.value} value={r.value}>{role(r.value)}</option>
              ))}
            </select>
          </label>
        </div>

        <fieldset className="field">
          <legend>{t("p_level")}</legend>
          <div className="segmented">
            {meta.levels.map((l) => (
              <label key={l.value} className={draft.level === l.value ? "is-on" : ""}>
                <input type="radio" name="level" value={l.value} checked={draft.level === l.value} onChange={() => setDraft({ ...draft, level: l.value })} />
                {level(l.value)}
              </label>
            ))}
          </div>
        </fieldset>

        <label className="field">
          <span>{t("p_cv")}</span>
          <textarea rows={7} value={draft.cv_text} onChange={(e) => setDraft({ ...draft, cv_text: e.target.value })} dir="auto" />
          <small>{t("p_cv_hint")}</small>
        </label>
        <div className="cv-tools">
          <button type="button" className="btn btn-quiet" onClick={() => setDraft({ ...draft, cv_text: meta.sample_cv })}>{t("p_sample")}</button>
        </div>
        <div className="found" aria-live="polite">
          <h2 className="h-small">{t("p_found")}</h2>
          {skills.length ? (
            <ul className="tags">
              {skills.map((s) => <li key={s} className="tag tag-have" lang="en">{s}</li>)}
            </ul>
          ) : (
            <p className="muted">{t("p_found_none")}</p>
          )}
        </div>

        <div className="field-row">
          <label className="field">
            <span>{t("p_hours")}</span>
            <div className="range">
              <input type="range" min={1} max={20} value={draft.weekly_hours} onChange={(e) => setDraft({ ...draft, weekly_hours: Number(e.target.value) })} />
              <output>{t("p_hours_v", { n: draft.weekly_hours })}</output>
            </div>
          </label>
          <fieldset className="field">
            <legend>{t("p_lang")}</legend>
            <div className="segmented">
              {(["en", "ar"] as const).map((l) => (
                <label key={l} className={draft.language === l ? "is-on" : ""}>
                  <input type="radio" name="clang" checked={draft.language === l} onChange={() => setDraft({ ...draft, language: l })} />
                  {t(l === "en" ? "p_lang_en" : "p_lang_ar")}
                </label>
              ))}
            </div>
          </fieldset>
        </div>

        <section className="level-check" aria-labelledby="lc-h">
          <h2 id="lc-h">{t("p_check")}</h2>
          <p className="muted measure">{t("p_check_lede")}</p>
          <div className="lc-grid" role="table">
            {orderedTopics.map((tp) => {
              const v = draft.self_rated[tp.value];
              return (
                <div className={"lc-row" + (roleTopics.includes(tp.value) ? " is-core" : "")} role="row" key={tp.value}>
                  <span className="lc-topic" role="rowheader">{topic(tp.value)}</span>
                  <div className="lc-opts" role="radiogroup" aria-label={topic(tp.value)}>
                    {RATINGS.map((k, i) => (
                      <button type="button" key={k} role="radio" aria-checked={v === i} className={"lc-opt" + (v === i ? " is-on" : "")} onClick={() => rate(tp.value, v === i ? null : i)}>
                        <span className="lc-bars" aria-hidden>{[0, 1, 2].map((b) => <i key={b} className={b < i ? "on" : ""} />)}</span>
                        {t(k)}
                      </button>
                    ))}
                  </div>
                </div>
              );
            })}
          </div>
        </section>

        <div className="form-actions">
          <button type="submit" className="btn btn-primary">{t("p_save")}</button>
          {confirmReset ? (
            <div className="confirm" role="alertdialog" aria-label={t("p_reset")}>
              <p>{t("p_reset_confirm")}</p>
              <button type="button" className="btn btn-danger" onClick={() => { resetProfile(); setConfirmReset(false); }}>{t("p_reset_yes")}</button>
              <button type="button" className="btn btn-quiet" onClick={() => setConfirmReset(false)}>{t("cancel")}</button>
            </div>
          ) : (
            <button type="button" className="btn btn-quiet" onClick={() => setConfirmReset(true)}>{t("p_reset")}</button>
          )}
        </div>
      </form>
    </div>
  );
}
