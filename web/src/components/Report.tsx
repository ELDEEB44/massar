import { useState } from "react";
import { useNavigate } from "react-router-dom";
import { api, type ApplyResponse, type Report } from "../api";
import { useStore } from "../store";
import { Meter, scoreTone } from "./ui";

const CRIT_COLOR: Record<string, string> = {
  technical: "var(--line-ml)", relevance: "var(--nile)", depth: "var(--signal-deep)",
  problem_solving: "var(--line-biz)", communication: "var(--line-data)", completeness: "var(--line-sw)",
};

function appliedSet(): number[] {
  try {
    return JSON.parse(localStorage.getItem("masaar.applied") || "[]");
  } catch {
    return [];
  }
}

export default function ReportView({ report, dbId, jobId, onAgain }: { report: Report; dbId: number; jobId?: string | null; onAgain?: () => void }) {
  const { t, lang, meta, bi, topic, role, profile, setProfile } = useStore();
  const nav = useNavigate();
  const [applied, setApplied] = useState<ApplyResponse | null>(null);
  const [already, setAlready] = useState(() => appliedSet().includes(dbId));
  const [err, setErr] = useState<string | null>(null);
  const ar = lang === "ar";
  const verdict = report.verdict ? (ar ? report.verdict.ar : report.verdict.en) : null;
  const tone = scoreTone(report.overall_score);
  const weak = Object.entries(report.topic_scores ?? {}).filter(([, s]) => s < 70).map(([tp]) => tp);

  const apply = async () => {
    setErr(null);
    try {
      const r = await api.apply(profile, dbId, jobId ?? null);
      setProfile((p) => ({ ...p, evidence: r.evidence }));
      localStorage.setItem("masaar.applied", JSON.stringify([...appliedSet(), dbId]));
      setApplied(r);
      setAlready(true);
    } catch (e) {
      setErr((e as Error).message);
    }
  };

  return (
    <article className="report">
      <header className="report-head">
        <div className={"big-score tone-" + tone}>
          <b>{Math.round(report.overall_score)}</b>
          <span>{t("i_out_of")}</span>
        </div>
        <div>
          <h1>{verdict ?? t("r_title")}</h1>
          <p className="lede">{ar ? report.summary_ar : report.summary}</p>
          <p className="fine">{role(report.role)}, {bi(meta?.levels, report.level)}, {bi(meta?.kinds, report.kind)}</p>
        </div>
      </header>
      {report.notice ? <p className="callout">{report.notice}</p> : null}

      <div className="report-grid">
        <section aria-labelledby="rcrit">
          <h2 id="rcrit">{t("r_criteria")}</h2>
          {Object.entries(report.criterion_averages).map(([c, v]) => (
            <Meter key={c} value={v} label={bi(meta?.criteria, c)} color={CRIT_COLOR[c]} />
          ))}
          {report.expert_panel?.agreement_gap != null ? <p className="fine">{t("r_confidence", { g: report.expert_panel.agreement_gap })}</p> : null}
        </section>
        <section aria-labelledby="rplan">
          <h2 id="rplan">{t("r_plan")}</h2>
          <ol className="plan">
            {(ar ? report.recommendations_ar : report.recommendations).map((r, i) => <li key={i}>{r}</li>)}
          </ol>
          <div className="report-actions">
            {Object.keys(report.topic_scores ?? {}).length ? (
              already ? (
                <p className="ok-note">{t("r_applied")}</p>
              ) : (
                <>
                  <button type="button" className="btn btn-primary" onClick={apply}>{t("r_apply")}</button>
                  <p className="fine">{t("r_apply_note")}</p>
                </>
              )
            ) : null}
            {err ? <p className="error-note" role="alert">{err}</p> : null}
            {weak.length ? <button type="button" className="btn btn-quiet" onClick={() => nav("/courses")}>{t("r_courses")}</button> : null}
            {onAgain ? <button type="button" className="btn btn-quiet" onClick={onAgain}>{t("r_again")}</button> : null}
          </div>
          {applied ? (
            <div className="changes" aria-live="polite">
              <h3>{t("r_changes")}</h3>
              <ul>
                {Object.entries(applied.topic_changes).map(([tp, c]) => (
                  <li key={tp}>{topic(tp)}: {Math.round(c.before * 100)} → <b>{Math.round(c.after * 100)}</b></li>
                ))}
                {applied.chosen ? (
                  <li>{t("r_fit", { job: applied.chosen.title, a: Math.round(applied.chosen.fit_before * 100), b: Math.round(applied.chosen.fit_after * 100) })}</li>
                ) : null}
              </ul>
            </div>
          ) : null}
        </section>
      </div>

      {report.per_question?.length ? (
        <section aria-labelledby="rq">
          <h2 id="rq">{t("r_questions")}</h2>
          <ol className="qa-list">
            {report.per_question.map((q) => (
              <li key={q.number} className="qa">
                <details>
                  <summary>
                    <span className={"qa-score tone-" + scoreTone(q.overall)}>{Math.round(q.overall)}</span>
                    <span className="qa-q" lang="en">{q.question}</span>
                    <span className="qa-topic">{topic(q.topic)}</span>
                  </summary>
                  {ar && q.question_ar ? <p className="qa-ar" lang="ar">{q.question_ar}</p> : null}
                  <blockquote lang="en">{q.answer}</blockquote>
                  {q.missing_concepts.length ? <p><b>{t("r_missing")}:</b> <span lang="en">{q.missing_concepts.join(", ")}</span></p> : null}
                  <p className="model"><b>{t("r_model")}:</b> <span lang="en">{q.model_answer}</span></p>
                </details>
              </li>
            ))}
          </ol>
        </section>
      ) : null}
    </article>
  );
}
