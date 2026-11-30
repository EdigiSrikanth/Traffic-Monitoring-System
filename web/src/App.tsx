import { lazy, Suspense, useEffect, useState } from "react";
import { NavLink, Navigate, Route, Routes } from "react-router-dom";
import { ApiError, api, keyStore, refreshMediaToken } from "./api";
import Cameras from "./pages/Cameras";
import Setup from "./pages/Setup";
import Run from "./pages/Run";
import Analytics from "./pages/Analytics";
import Events from "./pages/Events";
import Flights from "./pages/Flights";

const Reports = lazy(() => import("./pages/Reports"));     // 3D deck (three.js): loaded only when opened
const AccuracyLab = lazy(() => import("./pages/AccuracyLab"));   // isolated feature (/api/geolab)

export default function App() {
  const [auth, setAuth] = useState<"checking" | "ok" | "need">("checking");

  const check = () =>
    api("/api/auth/check")
      .then(() => refreshMediaToken())
      .then(() => setAuth("ok"))
      .catch((e) => setAuth(e instanceof ApiError && e.status === 401 ? "need" : "ok"));
  useEffect(() => {
    check();
  }, []);
  useEffect(() => {
    if (auth !== "ok") return;
    const t = setInterval(refreshMediaToken, 60 * 60 * 1000);   // tokens live 8 h
    return () => clearInterval(t);
  }, [auth]);

  if (auth === "checking") return <div className="empty">Loading…</div>;
  if (auth === "need") return <Login onDone={check} />;

  return (
    <div className="app">
      <nav className="nav">
        <div className="brand">
          Traffic AI<span>video analytics</span>
        </div>
        <NavLink to="/cameras">Videos</NavLink>
        <NavLink to="/events">Events</NavLink>
        <NavLink to="/flights">Flight map</NavLink>
        <NavLink to="/reports">Reports</NavLink>
        <NavLink to="/accuracy-lab">Accuracy lab</NavLink>
        <div className="sub" style={{ padding: "18px 10px 0" }}>
          Upload a video, draw count lines and zones, calibrate, then process.
        </div>
      </nav>
      <main className="main">
        <Routes>
          <Route path="/" element={<Navigate to="/cameras" replace />} />
          <Route path="/cameras" element={<Cameras />} />
          <Route path="/cameras/:id/setup" element={<Setup />} />
          <Route path="/cameras/:id/run" element={<Run />} />
          <Route path="/cameras/:id/analytics" element={<Analytics />} />
          <Route path="/events" element={<Events />} />
          <Route path="/flights" element={<Flights />} />
          <Route path="/reports" element={<Suspense fallback={<div className="empty">Loading reports…</div>}><Reports /></Suspense>} />
          <Route path="/accuracy-lab" element={<Suspense fallback={<div className="empty">Loading…</div>}><AccuracyLab /></Suspense>} />
          <Route path="*" element={<div className="empty">Page not found</div>} />
        </Routes>
      </main>
    </div>
  );
}

function Login({ onDone }: { onDone: () => void }) {
  const [k, setK] = useState("");
  return (
    <div className="modal-bg">
      <form
        className="modal stack"
        style={{ width: 380 }}
        onSubmit={(e) => {
          e.preventDefault();
          keyStore.set(k.trim());
          onDone();
        }}
      >
        <h2>Traffic AI</h2>
        <div className="sub">Enter the API key (API_KEY in traffic-ai/.env).</div>
        <input autoFocus type="password" value={k} onChange={(e) => setK(e.target.value)} placeholder="API key" />
        <button className="primary" type="submit">Continue</button>
      </form>
    </div>
  );
}
