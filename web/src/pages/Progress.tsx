import { useCallback, useEffect, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { api, type Dashboard, type Report } from "../api";
import { useStore } from "../store";
import { ErrorNote, Meter, PageHead, Spinner, scoreTone } from "../components/ui";
import ReportView from "../components/Report";

export default function Progress() {
  const { id } = useParams();
  return id ? <PastReport dbId={Number(id)} /> : <Overview />;
}

function PastReport({ dbId }: { dbId: number }) {
  const { t } = useStore();
  const [r, setR] = useState<Report | null>(null);
  const [err, setErr] = useState<string | null>(null);
  useEffect(() => {
    api.report(dbId).then(setR).catch((e: Error) => setErr(e.message));
  }, [dbId]);
  return (
    <div className="wrap">
      <Link to="/progress" className="btn btn-link">{t("back")}</Link>
      {err ? <ErrorNote message={err} /> : r ? <ReportView report={r} dbId={dbId} /> : <Spinner label={t("loading")} />}
    </div>
  );
}

function Overview() {
  const { t, meta, bi, topic, role, lang } = useStore();
  const nav = useNavigate();
  const [d, setD] = useState<Dashboard | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const load = useCallback(() => {
    setErr(null);
    api.dashboard().then(setD).catch((e: Error) => setErr(e.message));
  }, [meta]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(load, [load]);

  return (
    <div className="wrap progress">
      <PageHead title={t("d_title")} />
      {err ? <ErrorNote message={err} onRetry={load} /> : null}
      {!d && !err ? <Spinner label={t("loading")} /> : null}
      {d && d.count === 0 ? (
        <div className="empty">
          <p>{t("d_empty")}</p>
          <Link to="/interview" className="btn btn-primary">{t("i_start")}</Link>
        </div>
      ) : null}
      {d && d.count > 0 ? (
        <>
          <dl className="kpis">
            <div><dt>{t("d_count")}</dt><dd>{d.count}</dd></div>
            <div><dt>{t("d_avg")}</dt><dd>{d.average?.toFixed(0)}</dd></div>
            <div><dt>{t("d_best")}</dt><dd>{d.best?.toFixed(0)}</dd></div>
          </dl>
          <div className="progress-grid">
            <section aria-labelledby="tr-h">
              <h2 id="tr-h">{t("d_trend")}</h2>
              <Trend points={d.trend.map((p) => p.score)} rtl={lang === "ar"} />
            </section>
            <section aria-labelledby="cr-h">
              <h2 id="cr-h">{t("d_criteria")}</h2>
              {Object.entries(d.criteria).map(([c, v]) => <Meter key={c} value={v} label={bi(meta?.criteria, c)} />)}
            </section>
          </div>
          {d.topics.length ? (
            <section aria-labelledby="tp-h">
              <h2 id="tp-h">{t("d_topics")}</h2>
              <ul className="weak-topics">
                {d.topics.slice(0, 5).map((x) => (
                  <li key={x.topic}>
                    <span className={"qa-score tone-" + scoreTone(x.score)}>{Math.round(x.score)}</span>
                    <span>{topic(x.topic)}</span>
                    <button type="button" className="btn btn-link" onClick={() => nav("/interview", { state: { focus: [x.topic] } })}>{t("c_practise", { t: topic(x.topic) })}</button>
                  </li>
                ))}
              </ul>
            </section>
          ) : null}
          <section aria-labelledby="hs-h">
            <h2 id="hs-h">{t("d_history")}</h2>
            <ol className="sessions">
              {d.sessions.map((s) => (
                <li key={s.id}>
                  <Link to={`/progress/${s.id}`} className="session">
                    <span className={"qa-score tone-" + scoreTone(s.overall_score)}>{Math.round(s.overall_score)}</span>
                    <span className="s-main">
                      <b>{role(s.role)}</b>
                      <span className="muted">{bi(meta?.levels, s.level)}, {bi(meta?.kinds, s.kind)}, {t("d_answers", { n: s.questions })}</span>
                    </span>
                    <span className="s-verdict">{s.verdict?.[lang] ?? ""}</span>
                    <time className="muted" dateTime={s.created_at}>{new Date(s.created_at.replace(" ", "T")).toLocaleDateString(lang === "ar" ? "ar-EG" : "en-GB", { day: "numeric", month: "short" })}</time>
                  </Link>
                </li>
              ))}
            </ol>
          </section>
        </>
      ) : null}
    </div>
  );
}

function Trend({ points, rtl }: { points: number[]; rtl: boolean }) {
  const w = 560, h = 200, pad = 24;
  if (points.length === 0) return null;
  const x0 = (i: number) => (points.length === 1 ? w / 2 : pad + (i * (w - 2 * pad)) / (points.length - 1));
  const x = (i: number) => (rtl ? w - x0(i) : x0(i));
  const y = (v: number) => h - pad - (v / 100) * (h - 2 * pad);
  const d = points.map((v, i) => `${i ? "L" : "M"}${x(i).toFixed(1)} ${y(v).toFixed(1)}`).join(" ");
  return (
    <svg className="trend" viewBox={`0 0 ${w} ${h}`} role="img" aria-label={points.map((p) => Math.round(p)).join(", ")}>
      {[25, 50, 75].map((g) => (
        <g key={g}>
          <line x1={pad} x2={w - pad} y1={y(g)} y2={y(g)} className="grid" />
          <text x={rtl ? w - pad + 6 : pad - 6} y={y(g) + 4} className="axis" textAnchor={rtl ? "start" : "end"}>{g}</text>
        </g>
      ))}
      <path d={d} className="trend-line" />
      {points.map((v, i) => (
        <circle key={i} cx={x(i)} cy={y(v)} r={i === points.length - 1 ? 7 : 4.5} className={i === points.length - 1 ? "trend-last" : "trend-dot"} />
      ))}
    </svg>
  );
}
