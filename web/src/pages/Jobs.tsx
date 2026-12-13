import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useNavigate } from "react-router-dom";
import { api, type Job, type JobsResponse } from "../api";
import { useStore } from "../store";
import { ErrorNote, PageHead, Spinner, useToast } from "../components/ui";

const PART_COLOR: Record<string, string> = {
  coverage: "var(--nile)", content: "var(--line-data)", level: "var(--signal)", apriori: "var(--line-ml)",
  cluster: "var(--line-biz)", popularity: "var(--ink-3)", cf: "var(--line-sw)",
};

export default function Jobs() {
  const { t, profile, dismissed, setDismissed, topic, meta, lang } = useStore();
  const nav = useNavigate();
  const [data, setData] = useState<JobsResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [sel, setSel] = useState<string | null>(null);
  const [fam, setFam] = useState("all");
  const [diversity, setDiversity] = useState(0);
  const [toast, say] = useToast();
  const detailRef = useRef<HTMLDivElement>(null);

  const load = useCallback(() => {
    setError(null);
    api.jobs(profile, dismissed, diversity).then((d) => {
      setData(d);
      setSel((s) => (s && d.jobs.some((j) => j.id === s) ? s : d.jobs[0]?.id ?? null));
    }).catch((e: Error) => setError(e.message));
  }, [profile, dismissed, diversity, meta]);
  useEffect(load, [load]);

  const families = useMemo(() => [...new Set((data?.jobs ?? []).map((j) => j.family))], [data]);
  const visible = (data?.jobs ?? []).filter((j) => fam === "all" || j.family === fam);
  const job = data?.jobs.find((j) => j.id === sel) ?? null;

  const pick = (id: string) => {
    setSel(id);
    if (window.matchMedia("(max-width: 900px)").matches) window.setTimeout(() => detailRef.current?.scrollIntoView({ behavior: "smooth", block: "start" }), 30);
  };

  const interview = (j: Job) =>
    nav("/interview", { state: { focus: j.focus, role: meta?.roles.some((r) => r.value === j.role) ? j.role : profile.target_role, job: { id: j.id, title: j.title } } });

  return (
    <div className="wrap jobs">
      <PageHead title={t("j_title")} lede={t("j_lede")}>
        {data ? <p className="fine">{t("j_synthetic", { n: data.catalog_size })}</p> : null}
      </PageHead>
      {error ? <ErrorNote message={error} onRetry={load} /> : null}
      {!data && !error ? <Spinner label={t("loading")} /> : null}
      {data ? (
        <>
          {data.is_cold ? <p className="callout">{t("j_cold")}</p> : null}
          {data.constraint_matches !== null && data.constraint_matches < 10 ? <p className="muted">{t("j_fewer", { n: data.constraint_matches })}</p> : null}
          <div className="jobs-tools">
            {families.length > 1 ? (
              <div className="segmented segmented-small" role="radiogroup" aria-label={t("j_all")}>
                {["all", ...families].map((f) => (
                  <label key={f} className={fam === f ? "is-on" : ""}>
                    <input type="radio" name="fam" checked={fam === f} onChange={() => setFam(f)} />
                    {f !== "all" ? <i className={"fam-dot fam-" + f} aria-hidden /> : null}
                    {f === "all" ? t("j_all") : meta?.families[f]?.[lang] ?? f}
                  </label>
                ))}
              </div>
            ) : null}
            <label className="range range-inline" title={t("j_diverse_hint")}>
              <span>{t("j_diverse")}</span>
              <input type="range" min={0} max={0.8} step={0.1} value={diversity} onChange={(e) => setDiversity(Number(e.target.value))} />
            </label>
            {dismissed.length ? <button type="button" className="btn btn-link" onClick={() => setDismissed([])}>{t("j_restore", { n: dismissed.length })}</button> : null}
          </div>

          <div className="jobs-layout">
            <ol className="job-list">
              {visible.map((j) => (
                <li key={j.id}>
                  <button type="button" className={"job-row fam-" + j.family + (j.id === sel ? " is-sel" : "")} aria-current={j.id === sel} onClick={() => pick(j.id)}>
                    <span className="jr-rank">{j.rank}</span>
                    <span className="jr-main">
                      <b lang="en">{j.title}</b>
                      <span className="jr-meta" lang="en">{j.company}, {j.location}</span>
                      <span className="jr-tags">
                        {j.matched.slice(0, 3).map((x) => <span key={x} className="tag tag-have">{topic(x)}</span>)}
                        {j.missing.slice(0, 2).map((x) => <span key={x} className="tag tag-gap">{topic(x)}</span>)}
                      </span>
                    </span>
                    <span className="jr-score">
                      <b>{Math.round(j.score * 100)}%</b>
                      <span>{t("j_match")}</span>
                    </span>
                  </button>
                </li>
              ))}
            </ol>

            <div className="job-detail" ref={detailRef}>
              {job ? (
                <JobDetail job={job} onInterview={() => interview(job)} onSkip={() => { setDismissed([...dismissed, job.id]); say(t("j_skip_note")); }}
                  onCourses={() => nav("/courses")} />
              ) : (
                <p className="muted">{t("j_pick")}</p>
              )}
            </div>
          </div>

          {data.gaps.length ? (
            <section className="gaps" aria-labelledby="gp-h">
              <h2 id="gp-h">{t("j_gaps_title")}</h2>
              <div className="gap-grid">
                {data.gaps.map((g) => (
                  <article key={g.topic} className="gap">
                    <h3>{topic(g.topic)}</h3>
                    <p className="muted">{t("j_gap_card", { n: g.jobs })}</p>
                    <div className="gap-bar" aria-hidden>
                      <span style={{ inlineSize: `${g.coverage_before * 100}%` }} />
                      <span className="after" style={{ inlineSize: `${Math.max(0, g.coverage_after - g.coverage_before) * 100}%` }} />
                    </div>
                    <p>{t("j_whatif", { a: Math.round(g.coverage_before * 100), b: Math.round(g.coverage_after * 100) })}</p>
                    <button type="button" className="btn btn-link" onClick={() => nav("/courses")}>{t("j_courses")}</button>
                  </article>
                ))}
              </div>
            </section>
          ) : null}

          {data.next_skills.length ? (
            <section className="next-skills">
              <h2 className="h-small">{t("j_next_skills")}</h2>
              <ul className="tags">
                {data.next_skills.map((s) => <li key={s.skill} className="tag" lang="en">{s.skill} <small>{Math.round(s.confidence * 100)}%</small></li>)}
              </ul>
            </section>
          ) : null}
        </>
      ) : null}
      {toast}
    </div>
  );
}

function JobDetail({ job, onInterview, onSkip, onCourses }: { job: Job; onInterview: () => void; onSkip: () => void; onCourses: () => void }) {
  const { t, topic, level, meta, lang } = useStore();
  const total = Object.values(job.parts).reduce((a, b) => a + b, 0);
  const reqs = Object.entries(job.requirements).sort((a, b) => b[1] - a[1]);
  return (
    <article className={"jd fam-" + job.family} aria-live="polite">
      <p className="jd-fam"><i className={"fam-dot fam-" + job.family} aria-hidden />{meta?.families[job.family]?.[lang]}</p>
      <h2 lang="en">{job.title}</h2>
      <p className="jd-meta"><span lang="en">{job.company}</span>, <span lang="en">{job.location}</span>, {level(job.level)}</p>
      <div className="jd-score">
        <b>{Math.round(job.score * 100)}%</b> {t("j_match")}
        <span className={"lvl lvl-" + job.level_fit}>{t(job.level_fit === "ok" ? "j_lvl_ok" : job.level_fit === "up" ? "j_lvl_up" : "j_lvl_down")}</span>
      </div>

      <h3>{t("j_why")}</h3>
      <ul className="why">
        <li>{t("j_cover", { n: job.matched.length, total: reqs.length })}</li>
        {job.missing.length ? <li>{t("j_gaps")}: {job.missing.slice(0, 3).map(topic).join(", ")}</li> : <li>{t("j_none")}</li>}
      </ul>

      <h3>{t("j_asks")}</h3>
      <ul className="req-list">
        {reqs.map(([tp, w]) => {
          const have = job.have[tp] ?? 0;
          const ok = job.matched.includes(tp);
          return (
            <li key={tp} className={ok ? "is-have" : "is-gap"}>
              <span className="req-name">{topic(tp)}{job.evidence[tp] ? <small> ({t("src_interview")})</small> : null}</span>
              <span className="req-bar" aria-hidden>
                <span className="need" style={{ inlineSize: `${w * 100}%` }} />
                <span className="have" style={{ inlineSize: `${Math.min(have, 1) * 100}%` }} />
              </span>
              <span className="req-state">{ok ? t("j_have") : t("j_need")}</span>
            </li>
          );
        })}
      </ul>

      <div className="jd-actions">
        <button type="button" className="btn btn-primary" onClick={onInterview}>{t("j_interview")}</button>
        <p className="fine">{t("j_focus_note", { t: job.focus.slice(0, 3).map(topic).join(", ") })}</p>
        <div className="jd-secondary">
          {job.missing.length ? <button type="button" className="btn btn-quiet" onClick={onCourses}>{t("j_courses")}</button> : null}
          <button type="button" className="btn btn-quiet" onClick={onSkip}>{t("j_skip")}</button>
        </div>
      </div>

      {total > 0 ? (
        <details className="parts">
          <summary>{t("j_score")}</summary>
          <div className="parts-bar" aria-hidden>
            {Object.entries(job.parts).map(([k, v]) => <span key={k} style={{ inlineSize: `${(100 * v) / total}%`, background: PART_COLOR[k] }} />)}
          </div>
          <ul className="parts-legend">
            {Object.entries(job.parts).sort((a, b) => b[1] - a[1]).map(([k, v]) => (
              <li key={k}><i style={{ background: PART_COLOR[k] }} aria-hidden />{meta?.parts[k]?.[lang] ?? k} <b>{Math.round((100 * v) / total)}%</b></li>
            ))}
          </ul>
        </details>
      ) : null}
    </article>
  );
}
