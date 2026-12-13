import { useCallback, useEffect, useRef, useState } from "react";
import { useLocation } from "react-router-dom";
import { api, ApiError, type InterviewState } from "../api";
import { useStore } from "../store";
import { ErrorNote, Meter, PageHead, Spinner, scoreTone } from "../components/ui";
import ReportView from "../components/Report";

interface Incoming {
  focus?: string[];
  role?: string | null;
  job?: { id: string; title: string };
}

export default function Interview() {
  const { interviewId, setInterviewId, setInterviewLive, t } = useStore();
  const [state, setState] = useState<InterviewState | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (state) setInterviewLive(state.status === "active");
  }, [state, setInterviewLive]);

  useEffect(() => {
    if (!interviewId) {
      setState(null);
      return;
    }
    api.getInterview(interviewId).then(setState).catch((e: Error) => {
      if (e instanceof ApiError && /no longer/.test(e.message)) {
        setInterviewId(null);
        setError(t("i_lost"));
      } else setError(e.message);
    });
  }, [interviewId, setInterviewId, t]);

  if (interviewId && !state && !error) return <div className="wrap"><Spinner label={t("loading")} /></div>;
  if (!interviewId || !state) return <Setup error={error} onStarted={(s) => { setError(null); setState(s); setInterviewId(s.id); }} />;
  if (state.status === "completed" && state.report)
    return (
      <div className="wrap">
        <ReportView report={state.report} dbId={state.db_id} jobId={state.job_id} onAgain={() => { setInterviewId(null); setState(null); }} />
      </div>
    );
  return <Live state={state} onState={setState} />;
}

function Setup({ onStarted, error }: { onStarted: (s: InterviewState) => void; error: string | null }) {
  const { t, meta, profile, role, bi } = useStore();
  const loc = useLocation();
  const inc = (loc.state ?? {}) as Incoming;
  const [cfg, setCfg] = useState(() => ({
    role: inc.role ?? profile.target_role ?? "Data Analyst",
    level: profile.level || "Junior",
    kind: "Technical",
    difficulty_mode: "Adaptive",
    total: 5,
  }));
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(error);

  if (!meta) return <div className="wrap"><Spinner label={t("loading")} /></div>;

  const start = async () => {
    setBusy(true);
    setErr(null);
    try {
      const s = await api.startInterview({
        ...cfg,
        candidate: profile.name || "Candidate",
        focus_topics: inc.focus ?? null,
        job_id: inc.job?.id ?? null,
      });
      onStarted(s);
    } catch (e) {
      setErr((e as Error).message);
    } finally {
      setBusy(false);
    }
  };

  const seg = (name: keyof typeof cfg, list: { value: string; en: string; ar: string }[]) => (
    <div className="segmented">
      {list.map((x) => (
        <label key={x.value} className={cfg[name] === x.value ? "is-on" : ""}>
          <input type="radio" name={name} checked={cfg[name] === x.value} onChange={() => setCfg({ ...cfg, [name]: x.value })} />
          {bi(list, x.value)}
        </label>
      ))}
    </div>
  );

  return (
    <div className="wrap interview-setup">
      <PageHead title={t("i_title")} lede={t("i_lede")}>
        {inc.job ? <p className="callout">{t("i_for_job", { job: inc.job.title })}</p> : null}
        {!inc.job && inc.focus?.length ? <p className="callout">{t("j_focus_note", { t: inc.focus.join(", ") })}</p> : null}
      </PageHead>
      {err ? <ErrorNote message={err} /> : null}
      <form className="setup-form" onSubmit={(e) => { e.preventDefault(); start(); }}>
        <label className="field">
          <span>{t("i_role")}</span>
          <select value={cfg.role} onChange={(e) => setCfg({ ...cfg, role: e.target.value })}>
            {meta.roles.map((r) => <option key={r.value} value={r.value}>{role(r.value)}</option>)}
          </select>
        </label>
        <fieldset className="field"><legend>{t("i_level")}</legend>{seg("level", meta.levels)}</fieldset>
        <fieldset className="field"><legend>{t("i_kind")}</legend>{seg("kind", meta.kinds)}</fieldset>
        <fieldset className="field"><legend>{t("i_diff")}</legend>{seg("difficulty_mode", meta.difficulties)}</fieldset>
        <label className="field">
          <span>{t("i_n")}</span>
          <div className="range">
            <input type="range" min={3} max={10} value={cfg.total} onChange={(e) => setCfg({ ...cfg, total: Number(e.target.value) })} />
            <output>{cfg.total} · {t("i_minutes", { m: cfg.total * 3 })}</output>
          </div>
        </label>
        <div className="form-actions">
          <button type="submit" className="btn btn-primary" disabled={busy}>{busy ? t("loading") : t("i_start")}</button>
        </div>
        <p className="fine">{meta.engine.provider}, {meta.engine.embedder}</p>
      </form>
    </div>
  );
}

function Live({ state, onState }: { state: InterviewState; onState: (s: InterviewState) => void }) {
  const { t, lang, meta, bi, topic } = useStore();
  const [answer, setAnswer] = useState("");
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [confirmEnd, setConfirmEnd] = useState(false);
  const started = useRef(Date.now());
  const qRef = useRef<HTMLHeadingElement>(null);
  const q = state.question!;
  const last = state.history[state.history.length - 1];
  const ar = lang === "ar";

  useEffect(() => {
    started.current = Date.now();
    setAnswer("");
    window.scrollTo({ top: 0 });
    qRef.current?.focus({ preventScroll: true });
  }, [state.number]);

  const submit = useCallback(async () => {
    if (!answer.trim()) {
      setErr(t("i_write_first"));
      return;
    }
    setBusy(true);
    setErr(null);
    try {
      const r = await api.answer(state.id, answer, (Date.now() - started.current) / 1000);
      onState(r.state);
    } catch (e) {
      setErr((e as Error).message);
    } finally {
      setBusy(false);
    }
  }, [answer, state.id, onState, t]);

  const end = async () => {
    setBusy(true);
    try {
      onState(await api.finish(state.id));
    } catch (e) {
      setErr((e as Error).message);
    } finally {
      setBusy(false);
    }
  };

  const demo = async (quality: "strong" | "partial" | "weak") => {
    try {
      setAnswer((await api.demo(state.id, quality)).answer);
    } catch (e) {
      setErr((e as Error).message);
    }
  };

  const speak = () => {
    if (!("speechSynthesis" in window)) return;
    window.speechSynthesis.cancel();
    const u = new SpeechSynthesisUtterance(q.text);
    u.lang = "en-US";
    window.speechSynthesis.speak(u);
  };

  return (
    <div className="wrap live">
      <ol className="q-line" aria-label={t("i_q_of", { n: state.number, t: state.total })}>
        {Array.from({ length: state.total }, (_, i) => {
          const h = state.history[i];
          const cls = h ? "is-done tone-" + scoreTone(h.evaluation.overall) : i + 1 === state.number ? "is-now" : "";
          return (
            <li key={i} className={cls}>
              <span>{h ? Math.round(h.evaluation.overall) : i + 1}</span>
            </li>
          );
        })}
      </ol>
      <p className="fine">
        {bi(meta?.roles, state.config.role)}, {bi(meta?.difficulties, state.difficulty)}
        {state.config.focus_topics?.length ? `, ${state.config.focus_topics.map(topic).join(", ")}` : ""}
      </p>

      <div className="live-grid">
        <section className="q-card" aria-labelledby="qtext">
          <p className={"q-src src-" + q.source}>{t("i_q_of", { n: state.number, t: state.total })}. {t("src_" + q.source)}</p>
          <h1 id="qtext" ref={qRef} tabIndex={-1} lang="en" dir="ltr">{q.text}</h1>
          {ar && q.text_ar ? <p className="q-ar" lang="ar">{q.text_ar}</p> : null}
          <p className="tip">{t(q.kind === "behavioral" || q.kind === "hr" ? "i_tip_beh" : "i_tip_tech")}</p>
          <button type="button" className="btn btn-link" onClick={speak}>{t("i_read_aloud")}</button>

          <label className="field">
            <span className="sr-only">{t("i_answer")}</span>
            <textarea rows={8} lang="en" dir="ltr" value={answer} placeholder={t("i_placeholder")} onChange={(e) => setAnswer(e.target.value)}
              onKeyDown={(e) => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) submit(); }} disabled={busy} />
          </label>
          {err ? <p className="error-note" role="alert">{err}</p> : null}
          <div className="answer-actions">
            <button type="button" className="btn btn-primary" onClick={submit} disabled={busy}>{busy ? t("i_marking") : t("i_submit")}</button>
            {confirmEnd ? (
              <div className="confirm">
                <p>{t("i_end_confirm", { n: state.history.length })}</p>
                <button type="button" className="btn btn-danger" onClick={end}>{t("i_end_yes")}</button>
                <button type="button" className="btn btn-quiet" onClick={() => setConfirmEnd(false)}>{t("i_keep")}</button>
              </div>
            ) : (
              <button type="button" className="btn btn-quiet" onClick={() => setConfirmEnd(true)}>{t("i_end")}</button>
            )}
          </div>
          <details className="demo">
            <summary>{t("i_demo")}</summary>
            <div className="demo-btns">
              <button type="button" className="btn btn-chip" onClick={() => demo("strong")}>{t("i_demo_strong")}</button>
              <button type="button" className="btn btn-chip" onClick={() => demo("partial")}>{t("i_demo_partial")}</button>
              <button type="button" className="btn btn-chip" onClick={() => demo("weak")}>{t("i_demo_weak")}</button>
            </div>
          </details>
        </section>

        <aside className="margin" aria-live="polite">
          {last ? (
            <>
              <h2 className="h-small">{t("i_last")}</h2>
              <div className={"big-score tone-" + scoreTone(last.evaluation.overall)}>
                <b>{Math.round(last.evaluation.overall)}</b>
                <span>{t("i_out_of")}</span>
              </div>
              <dl className="stats-mini">
                <div><dt>{t("i_words")}</dt><dd>{last.evaluation.signals.words}</dd></div>
                <div><dt>{t("i_terms")}</dt><dd>{last.evaluation.matched_terms.length}</dd></div>
                <div><dt>{t("i_fillers")}</dt><dd>{last.evaluation.signals.filler_count}</dd></div>
                <div><dt>{t("i_time")}</dt><dd>{last.seconds ? `${Math.floor(last.seconds / 60)}:${String(Math.round(last.seconds % 60)).padStart(2, "0")}` : "–"}</dd></div>
              </dl>
              {meta?.criteria.map((c) => <Meter key={c.value} value={last.evaluation[c.value as "technical"] as number} label={c[lang]} />)}
              <ul className="notes">
                {(ar ? last.evaluation.strengths_ar : last.evaluation.strengths)?.slice(0, 2).map((s, i) => <li key={"s" + i} className="note-good"><b>{t("i_worked")}:</b> {s}</li>)}
                {(ar ? last.evaluation.weaknesses_ar : last.evaluation.weaknesses)?.slice(0, 2).map((s, i) => <li key={"w" + i} className="note-weak"><b>{t("i_short")}:</b> {s}</li>)}
              </ul>
              <p className="decision"><b>{t("i_next_because")}:</b> {ar && last.decision.reason_ar ? last.decision.reason_ar : last.decision.reason}</p>
            </>
          ) : (
            <>
              <h2 className="h-small">{t("r_criteria")}</h2>
              <p className="muted">{t("i_marks_empty")}</p>
              {meta?.criteria.map((c) => <Meter key={c.value} value={0} label={c[lang]} />)}
            </>
          )}
        </aside>
      </div>
    </div>
  );
}
