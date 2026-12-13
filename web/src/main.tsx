import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { BrowserRouter, Navigate, Route, Routes, useLocation } from "react-router-dom";
import { useEffect } from "react";
import { StoreProvider, useStore } from "./store";
import { LangSwitch, RouteNav, Wordmark, ErrorNote } from "./components/ui";
import Home from "./pages/Home";
import ProfilePage from "./pages/Profile";
import Courses from "./pages/Courses";
import Jobs from "./pages/Jobs";
import Interview from "./pages/Interview";
import Progress from "./pages/Progress";
import "./styles.css";

function ScrollTop() {
  const { pathname } = useLocation();
  useEffect(() => {
    window.scrollTo(0, 0);
    document.getElementById("main")?.focus({ preventScroll: true });
  }, [pathname]);
  return null;
}

function Shell() {
  const { t, metaError, reloadMeta } = useStore();
  const { pathname } = useLocation();
  const home = pathname === "/";
  return (
    <div className={"shell" + (home ? " is-home" : "")}>
      <a className="skip" href="#main">{t("skip")}</a>
      <header className="topbar">
        <Wordmark />
        <RouteNav />
        <LangSwitch />
      </header>
      <main id="main" tabIndex={-1}>
        {metaError ? <div className="wrap"><ErrorNote global message={metaError} onRetry={reloadMeta} /></div> : null}
        <Routes>
          <Route path="/" element={<Home />} />
          <Route path="/profile" element={<ProfilePage />} />
          <Route path="/courses" element={<Courses />} />
          <Route path="/jobs" element={<Jobs />} />
          <Route path="/interview" element={<Interview />} />
          <Route path="/progress" element={<Progress />} />
          <Route path="/progress/:id" element={<Progress />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </main>
      <footer className="footer"><div className="wrap">{t("footer")}</div></footer>
    </div>
  );
}

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <StoreProvider>
      <BrowserRouter>
        <ScrollTop />
        <Shell />
      </BrowserRouter>
    </StoreProvider>
  </StrictMode>,
);
