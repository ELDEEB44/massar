import { useEffect, useRef, useState, type ReactNode } from "react";
import { NavLink, Link, useLocation } from "react-router-dom";
import { useStore } from "../store";
import { SERVER_DOWN } from "../api";

export function Mark({ size = 36, title }: { size?: number; title?: string }) {
  return (
    <svg className="mark" width={size} height={size} viewBox="0 0 256 256" role={title ? "img" : undefined} aria-hidden={title ? undefined : true} aria-label={title}>
      <rect width="256" height="256" rx="64" fill="var(--nile)" />
      <path d="M60 196h44a28 28 0 0 0 28-28V120a28 28 0 0 1 28-28h20" fill="none" stroke="#fff" strokeWidth="26" strokeLinecap="round" strokeLinejoin="round" />
      <circle cx="196" cy="92" r="22" fill="var(--signal)" />
    </svg>
  );
}

export function Wordmark() {
  const { t, lang } = useStore();
  return (
    <Link to="/" className="wordmark" aria-label={t("brand")}>
      <Mark size={34} />
      <span className="wm-en" lang="en">masaar</span>
      <span className="wm-ar" lang="ar">مسار</span>
      <span className="sr-only">{lang === "ar" ? "الصفحة الرئيسية" : "Home"}</span>
    </Link>
  );
}

const STOPS = [
  { to: "/profile", key: "nav_profile" },
  { to: "/courses", key: "nav_courses" },
  { to: "/jobs", key: "nav_jobs" },
  { to: "/interview", key: "nav_interview" },
  { to: "/progress", key: "nav_progress" },
] as const;

export function RouteNav() {
  const { t, interviewLive } = useStore();
  const { pathname } = useLocation();
  const navRef = useRef<HTMLElement>(null);
  useEffect(() => {
    navRef.current?.querySelector(".is-here")?.scrollIntoView({ inline: "center", block: "nearest" });
  }, [pathname]);
  return (
    <nav className="route-nav" aria-label={t("nav_label")} ref={navRef}>
      <ol>
        {STOPS.map((s) => (
          <li key={s.to}>
            <NavLink to={s.to} className={({ isActive }) => "stop" + (isActive ? " is-here" : "")}>
              {({ isActive }) => (
                <>
                  <span className="stop-dot" aria-hidden />
                  <span className="stop-name">{t(s.key)}</span>
                  {s.to === "/interview" && interviewLive && !isActive ? <span className="stop-live" aria-label="in progress" /> : null}
                  {isActive ? <span className="sr-only">({t("you_are_here")})</span> : null}
                </>
              )}
            </NavLink>
          </li>
        ))}
      </ol>
    </nav>
  );
}

export function LangSwitch() {
  const { t, lang, setLang } = useStore();
  return (
    <button type="button" className="lang-switch" onClick={() => setLang(lang === "ar" ? "en" : "ar")} aria-label={t("lang_switch_label")} lang={lang === "ar" ? "en" : "ar"}>
      {t("lang_switch")}
    </button>
  );
}

const KNOTS: [number, number][] = [[0, 0], [0.35, 0.4], [0.65, 0.8], [1, 1]];
const STOP_AT = [0, 0.4, 0.8];

function along(p: number): number {
  const x = Math.max(0, Math.min(1, p));
  for (let i = 1; i < KNOTS.length; i++) {
    const [p0, v0] = KNOTS[i - 1];
    const [p1, v1] = KNOTS[i];
    if (x <= p1) return v0 + ((x - p0) / (p1 - p0)) * (v1 - v0);
  }
  return 1;
}

export function LevelLine({ p, band, labels, compact = false }: { p: number; band: number; labels: string[]; compact?: boolean }) {
  const pos = along(p);
  return (
    <div className={"level-line" + (compact ? " is-compact" : "")} role="img" aria-label={`${labels[band]} (${Math.round(Math.max(0, Math.min(1, p)) * 100)}%)`}>
      <div className="ll-track" aria-hidden>
        <span className="ll-fill" style={{ inlineSize: `${pos * 100}%` }} />
        {STOP_AT.map((s, i) => (
          <span key={i} className={"ll-stop" + (i < band ? " is-past" : i === band ? " is-band" : "")} style={{ insetInlineStart: `${s * 100}%` }} />
        ))}
        <span className="ll-you" style={{ insetInlineStart: `${pos * 100}%` }} />
      </div>
      {compact ? null : (
        <div className="ll-labels" aria-hidden>
          {labels.map((l, i) => (
            <span key={i} className={i === band ? "is-band" : ""} style={{ insetInlineStart: `${STOP_AT[i] * 100}%` }}>{l}</span>
          ))}
        </div>
      )}
    </div>
  );
}

export function Pips({ band, label }: { band: number; label: string }) {
  return (
    <span className="pips" title={label}>
      {[0, 1, 2].map((i) => (
        <i key={i} className={i <= band ? "on" : ""} aria-hidden />
      ))}
      <span>{label}</span>
    </span>
  );
}

export function Meter({ value, label, color }: { value: number; label: string; color?: string }) {
  return (
    <div className="meter">
      <div className="meter-head">
        <span>{label}</span>
        <b>{Math.round(value)}</b>
      </div>
      <div className="meter-track" aria-hidden>
        <span style={{ inlineSize: `${Math.max(2, Math.min(100, value))}%`, background: color }} />
      </div>
    </div>
  );
}

export function scoreTone(s: number): string {
  return s >= 75 ? "good" : s >= 50 ? "mid" : "weak";
}

export function Spinner({ label }: { label: string }) {
  return (
    <div className="spinner" role="status">
      <span className="spinner-dot" aria-hidden />
      {label}
    </div>
  );
}

export function ErrorNote({ message, onRetry, global = false }: { message: string; onRetry?: () => void; global?: boolean }) {
  const { t, metaError } = useStore();
  const down = message === SERVER_DOWN;
  if (down && metaError && !global) return null;
  return (
    <div className="error-note" role="alert">
      <p>{down ? t("server_down") : message}</p>
      {onRetry ? <button type="button" className="btn btn-quiet" onClick={onRetry}>{t("retry")}</button> : null}
    </div>
  );
}

export function useToast(): [ReactNode, (msg: string) => void] {
  const [msg, setMsg] = useState<string | null>(null);
  useEffect(() => {
    if (!msg) return;
    const id = window.setTimeout(() => setMsg(null), 4200);
    return () => window.clearTimeout(id);
  }, [msg]);
  const node = (
    <div className="toast-region" aria-live="polite">
      {msg ? <div className="toast">{msg}</div> : null}
    </div>
  );
  return [node, setMsg];
}

export function PageHead({ title, lede, children }: { title: string; lede?: string; children?: ReactNode }) {
  return (
    <header className="page-head">
      <h1>{title}</h1>
      {lede ? <p className="lede">{lede}</p> : null}
      {children}
    </header>
  );
}

export function Bdi({ children }: { children: ReactNode }) {
  return <bdi>{children}</bdi>;
}
