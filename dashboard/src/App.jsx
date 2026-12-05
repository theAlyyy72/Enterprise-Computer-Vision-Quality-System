import { useEffect, useRef, useState } from "react";
import Models from "./Models.jsx";
import AwsMonitoring from "./AwsMonitoring.jsx";

const API = "http://127.0.0.1:8000";
const THRESHOLD = 0.9;
const STORAGE_KEY = "cvqs-history";

function loadHistory() {
  try {
    return JSON.parse(localStorage.getItem(STORAGE_KEY)) || [];
  } catch {
    return [];
  }
}

function pct(n, total) {
  return total ? `${((n / total) * 100).toFixed(1)}%` : "-";
}

function TrendChart({ items }) {
  const W = 640, H = 220, P = 32;
  const data = items.slice(-30);
  const x = (i) => P + (data.length < 2 ? 0 : (i * (W - 2 * P)) / (data.length - 1));
  const y = (v) => H - P - v * (H - 2 * P);
  const points = data.map((d, i) => `${x(i)},${y(d.confidence)}`).join(" ");
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="chart">
      {[0, 0.5, 1].map((v) => (
        <g key={v}>
          <line x1={P} x2={W - P} y1={y(v)} y2={y(v)} className="gridline" />
          <text x={2} y={y(v) + 4} className="axis">{Math.round(v * 100)}%</text>
        </g>
      ))}
      <line x1={P} x2={W - P} y1={y(THRESHOLD)} y2={y(THRESHOLD)} className="threshold" />
      <text x={W - P} y={y(THRESHOLD) - 6} textAnchor="end" className="axis">review threshold 90%</text>
      {data.length > 1 && <polyline points={points} className="line" />}
      {data.map((d, i) => (
        <circle key={d.id} cx={x(i)} cy={y(d.confidence)} r="4"
          className={d.decision === "FAIL" ? "dot-fail" : "dot-review"} />
      ))}
    </svg>
  );
}

export default function App() {
  const [page, setPage] = useState("dashboard");
  const [history, setHistory] = useState(loadHistory);
  const [last, setLast] = useState(null);
  const [preview, setPreview] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [online, setOnline] = useState(false);
  const fileRef = useRef(null);

  useEffect(() => {
    fetch(`${API}/openapi.json`)
      .then((r) => setOnline(r.ok))
      .catch(() => setOnline(false));
  }, [busy]);

  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(history.slice(-200)));
    } catch {
      // storage unavailable: keep the history in memory only
    }
  }, [history]);

  async function inspect(file) {
    if (!file) return;
    setBusy(true);
    setError("");
    setPreview(URL.createObjectURL(file));
    try {
      const body = new FormData();
      body.append("file", file);
      const res = await fetch(`${API}/predict`, { method: "POST", body });
      if (!res.ok) throw new Error(`API returned ${res.status}`);
      const result = await res.json();
      const entry = { id: Date.now(), time: new Date().toISOString(), name: file.name, ...result };
      setLast(entry);
      setHistory((h) => [...h, entry]);
    } catch (e) {
      setError(`Could not reach the API. Is uvicorn running? (${e.message})`);
    } finally {
      setBusy(false);
    }
  }

  function clearHistory() {
    setHistory([]);
    setLast(null);
    setPreview(null);
  }

  const total = history.length;
  const fails = history.filter((h) => h.decision === "FAIL").length;
  const reviews = total - fails;
  const avgMs = total ? Math.round(history.reduce((s, h) => s + h.latency_ms, 0) / total) : null;
  const label = (name) => name.replace(/_/g, " ");

  return (
    <div className="shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="logo">VQ</div>
          <div><strong>Vision Quality</strong><small>Defect inspection</small></div>
        </div>
        <nav>
          {[["dashboard", "Dashboard"], ["models", "Model Management"], ["aws", "AWS Monitoring"]].map(([id, name]) => (
            <div key={id} className={`navitem ${page === id ? "active" : ""}`} onClick={() => setPage(id)}>
              {name}
            </div>
          ))}
        </nav>
        <div className={`status ${online ? "ok" : "down"}`}>
          <span className="dot" /> API {online ? "online" : "offline"}
        </div>
      </aside>

      <main>
        {page === "models" ? <Models api={API} /> : page === "aws" ? <AwsMonitoring /> : (<>
        <header>
          <h1>Quality inspection overview</h1>
          <p>Steel surface defects: ResNet18 classifier with a confidence-based decision layer</p>
        </header>

        <section className="kpis">
          <div className="card kpi"><span>Total inspections</span><strong>{total}</strong></div>
          <div className="card kpi"><span>Auto-rejected (FAIL)</span><strong>{pct(fails, total)}</strong></div>
          <div className="card kpi"><span>Sent to review</span><strong>{pct(reviews, total)}</strong></div>
          <div className="card kpi"><span>Avg model time</span><strong>{avgMs === null ? "-" : `${avgMs} ms`}</strong></div>
        </section>

        <section className="panels">
          <div className="card">
            <div className="card-head">
              <h2>Confidence trend (last 30 inspections)</h2>
              <button className="link" onClick={clearHistory}>Clear history</button>
            </div>
            {total ? <TrendChart items={history} /> : <p className="muted">Inspect an image to see the trend.</p>}
          </div>

          <div className="card">
            <div className="card-head">
              <h2>Live inspection</h2>
              <span className={`pill ${online ? "" : "down"}`}>{online ? "Online" : "Offline"}</span>
            </div>
            <div className="preview" onClick={() => fileRef.current.click()}>
              {preview ? <img src={preview} alt="Inspected part" /> : <span>Click to choose a steel surface image</span>}
            </div>
            <input ref={fileRef} type="file" accept="image/*" hidden
              onChange={(e) => { inspect(e.target.files[0]); e.target.value = ""; }} />
            <button className="primary" disabled={busy} onClick={() => fileRef.current.click()}>
              {busy ? "Inspecting..." : "Inspect image"}
            </button>
            {error && <p className="error">{error}</p>}
            {last && (
              <div className="result">
                <span className={`badge ${last.decision.toLowerCase()}`}>{last.decision}</span>
                <div>
                  <strong>{label(last.defect)}</strong>
                  <small>{(last.confidence * 100).toFixed(1)}% confidence, {last.latency_ms} ms</small>
                </div>
              </div>
            )}
          </div>
        </section>

        <section className="card">
          <h2>Recent activity</h2>
          {total === 0 && <p className="muted">No inspections yet.</p>}
          <ul className="activity">
            {history.slice(-6).reverse().map((h) => (
              <li key={h.id}>
                <span className={`dot ${h.decision.toLowerCase()}`} />
                <span>
                  {h.decision === "FAIL" ? "Defect confirmed" : "Sent to review"}: {label(h.defect)} ({(h.confidence * 100).toFixed(1)}%)
                </span>
                <small>{h.name} | {new Date(h.time).toLocaleTimeString()}</small>
              </li>
            ))}
          </ul>
        </section>
        </>)}
      </main>
    </div>
  );
}