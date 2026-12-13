import { createContext, useCallback, useContext, useEffect, useMemo, useState, type ReactNode } from "react";
import { api, type Lang, type Meta, type Profile } from "./api";
import { translate, type Key } from "./i18n";

export const EMPTY_PROFILE: Profile = {
  name: "",
  cv_text: "",
  level: "Junior",
  target_role: null,
  locations: [],
  evidence: {},
  liked: [],
  self_rated: {},
  done_courses: [],
  language: "en",
  weekly_hours: 5,
};

interface Store {
  lang: Lang;
  setLang: (l: Lang) => void;
  t: (key: Key | string, vars?: Record<string, string | number>) => string;
  meta: Meta | null;
  metaError: string | null;
  reloadMeta: () => void;
  profile: Profile;
  setProfile: (p: Profile | ((p: Profile) => Profile)) => void;
  resetProfile: () => void;
  hasProfile: boolean;
  interviewId: string | null;
  interviewLive: boolean;
  setInterviewLive: (v: boolean) => void;
  setInterviewId: (id: string | null) => void;
  dismissed: string[];
  setDismissed: (d: string[]) => void;
  topic: (t: string) => string;
  role: (r: string) => string;
  level: (l: string) => string;
  bi: (list: { value: string; en: string; ar: string }[] | undefined, v: string) => string;
}

const Ctx = createContext<Store | null>(null);

function load<T>(key: string, fallback: T): T {
  try {
    const raw = localStorage.getItem(key);
    return raw ? { ...fallback, ...JSON.parse(raw) } : fallback;
  } catch {
    return fallback;
  }
}

function loadPlain<T>(key: string, fallback: T): T {
  try {
    const raw = localStorage.getItem(key);
    return raw ? (JSON.parse(raw) as T) : fallback;
  } catch {
    return fallback;
  }
}

export function StoreProvider({ children }: { children: ReactNode }) {
  const [lang, setLangState] = useState<Lang>(() => (localStorage.getItem("masaar.lang") === "ar" ? "ar" : "en"));
  const [profile, setProfileState] = useState<Profile>(() => load("masaar.profile", EMPTY_PROFILE));
  const [interviewId, setInterviewIdState] = useState<string | null>(() => localStorage.getItem("masaar.interview"));
  const [interviewLive, setInterviewLiveState] = useState(() => localStorage.getItem("masaar.interview.live") === "1");
  const [dismissed, setDismissedState] = useState<string[]>(() => loadPlain("masaar.dismissed", [] as string[]));
  const [meta, setMeta] = useState<Meta | null>(null);
  const [metaError, setMetaError] = useState<string | null>(null);

  const reloadMeta = useCallback(() => {
    setMetaError(null);
    api.meta().then(setMeta).catch((e: Error) => setMetaError(e.message));
  }, []);

  useEffect(reloadMeta, [reloadMeta]);

  useEffect(() => {
    if (!metaError) return;
    const id = window.setInterval(() => {
      api.meta().then((m) => { setMeta(m); setMetaError(null); }).catch(() => undefined);
    }, 3000);
    return () => window.clearInterval(id);
  }, [metaError]);

  useEffect(() => {
    document.documentElement.lang = lang;
    document.documentElement.dir = lang === "ar" ? "rtl" : "ltr";
    localStorage.setItem("masaar.lang", lang);
  }, [lang]);

  const setProfile = useCallback((p: Profile | ((p: Profile) => Profile)) => {
    setProfileState((prev) => {
      const next = typeof p === "function" ? p(prev) : p;
      localStorage.setItem("masaar.profile", JSON.stringify(next));
      return next;
    });
  }, []);

  const setInterviewId = useCallback((id: string | null) => {
    if (id) localStorage.setItem("masaar.interview", id);
    else localStorage.removeItem("masaar.interview");
    setInterviewIdState(id);
  }, []);

  const setInterviewLive = useCallback((v: boolean) => {
    localStorage.setItem("masaar.interview.live", v ? "1" : "0");
    setInterviewLiveState(v);
  }, []);

  const setDismissed = useCallback((d: string[]) => {
    localStorage.setItem("masaar.dismissed", JSON.stringify(d));
    setDismissedState(d);
  }, []);

  const value = useMemo<Store>(() => {
    const t = (key: Key | string, vars?: Record<string, string | number>) => translate(lang, key, vars);
    const bi = (list: { value: string; en: string; ar: string }[] | undefined, v: string) => {
      const hit = list?.find((x) => x.value === v);
      return hit ? hit[lang] : v;
    };
    return {
      lang,
      setLang: setLangState,
      t,
      meta,
      metaError,
      reloadMeta,
      profile,
      setProfile,
      resetProfile: () => {
        setProfile({ ...EMPTY_PROFILE, language: profile.language });
        setDismissed([]);
      },
      hasProfile: Boolean(profile.cv_text.trim() || profile.target_role || Object.keys(profile.self_rated).length || Object.keys(profile.evidence).length),
      interviewId,
      setInterviewId,
      interviewLive: Boolean(interviewId) && interviewLive,
      setInterviewLive,
      dismissed,
      setDismissed,
      topic: (x: string) => bi(meta?.topics, x),
      role: (x: string) => bi(meta?.roles, x),
      level: (x: string) => bi(meta?.levels, x),
      bi,
    };
  }, [lang, meta, metaError, reloadMeta, profile, setProfile, interviewId, setInterviewId, interviewLive, setInterviewLive, dismissed, setDismissed]);

  return <Ctx.Provider value={value}>{children}</Ctx.Provider>;
}

export function useStore(): Store {
  const s = useContext(Ctx);
  if (!s) throw new Error("useStore outside StoreProvider");
  return s;
}
