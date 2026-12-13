import { useEffect, useRef, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { useStore } from "../store";

const STATIONS = [
  ["st1", "st1d"],
  ["st2", "st2d"],
  ["st3", "st3d"],
  ["st4", "st4d"],
  ["st5", "st5d"],
] as const;

export default function Home() {
  const { t, meta, hasProfile, setProfile } = useStore();
  const nav = useNavigate();
  const metroRef = useRef<HTMLDivElement>(null);
  const [path, setPath] = useState("");

  useEffect(() => {
    const el = metroRef.current;
    if (!el) return;
    const draw = () => {
      const box = el.getBoundingClientRect();
      const pts = [...el.querySelectorAll<HTMLElement>(".ms-dot")].map((d) => {
        const r = d.getBoundingClientRect();
        return [r.left + r.width / 2 - box.left, r.top + r.height / 2 - box.top];
      });
      if (pts.length < 2 || getComputedStyle(el.querySelector(".ms-dot")!).position !== "absolute") return setPath("");
      let d = `M${pts[0][0]} ${pts[0][1]}`;
      for (let i = 1; i < pts.length; i++) {
        const [x0, y0] = pts[i - 1];
        const [x1, y1] = pts[i];
        if (Math.abs(y1 - y0) < 1) d += ` L${x1} ${y1}`;
        else {
          const mx = (x0 + x1) / 2;
          d += ` C${mx} ${y0} ${mx} ${y1} ${x1} ${y1}`;
        }
      }
      setPath(d);
    };
    draw();
    const ro = new ResizeObserver(draw);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const useSample = () => {
    if (!meta) return;
    setProfile((p) => ({ ...p, cv_text: meta.sample_cv, target_role: p.target_role ?? "Data Analyst", level: "Junior" }));
    nav("/courses");
  };

  return (
    <div className="home">
      <section className="hero wrap">
        <h1 className="hero-title">{t("home_title")}</h1>
        <p className="hero-lede">{t("home_lede")}</p>
        <div className="hero-actions">
          {hasProfile ? (
            <Link className="btn btn-primary" to="/courses">{t("home_continue")}</Link>
          ) : (
            <Link className="btn btn-primary" to="/profile">{t("home_cta")}</Link>
          )}
          <button type="button" className="btn btn-quiet" onClick={useSample} disabled={!meta}>{t("home_cta_sample")}</button>
        </div>
      </section>

      <section className="metro wrap" aria-labelledby="metro-h" ref={metroRef}>
        <h2 id="metro-h" className="sr-only">{t("nav_label")}</h2>
        {path ? (
          <svg className="metro-line" aria-hidden>
            <path d={path} pathLength={1} />
          </svg>
        ) : null}
        <ol className="metro-stops">
          {STATIONS.map(([n, d], i) => (
            <li key={n} className={i === 0 ? "is-start" : i === STATIONS.length - 1 ? "is-end" : ""} style={{ ["--i" as string]: i }}>
              <span className="ms-dot" aria-hidden />
              <b>{t(n)}</b>
              <span>{t(d)}</span>
            </li>
          ))}
        </ol>
      </section>

      <section className="facts wrap">
        {meta ? (
          <ul>
            <li><b>{meta.catalog.courses}</b> {t("f_courses")}</li>
            <li><b>{meta.catalog.jobs}</b> {t("f_jobs")}</li>
            <li><b>{meta.roles.length}</b> {t("f_paths")}</li>
            <li><b>2</b> {t("f_langs")}</li>
          </ul>
        ) : null}
        <p className="fine">{t("home_honest")}</p>
      </section>
    </div>
  );
}
