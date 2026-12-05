import { useEffect, useState } from "react";

const SERVING = "resnet"; // the model loaded by src/api.py

export default function Models({ api }) {
  const [rows, setRows] = useState(null);
  const [error, setError] = useState("");

  useEffect(() => {
    fetch(`${api}/models`)
      .then((r) => r.json())
      .then(setRows)
      .catch(() => setError("Could not load the registry. Is the API running?"));
  }, [api]);

  return (
    <>
      <header>
        <h1>Model management</h1>
        <p>Versions registered with src/registry.py: metrics, git commit and weights hash</p>
      </header>
      <section className="card">
        {error && <p className="error">{error}</p>}
        {rows && rows.length === 0 && <p className="muted">No models registered yet.</p>}
        {rows && rows.length > 0 && (
          <div className="scroll">
            <table className="table">
              <thead>
                <tr>
                  <th>Model</th><th>Version</th><th>Registered</th><th>Git commit</th>
                  <th>Weights hash</th><th>Val acc</th><th>Test macro F1</th><th>Note</th><th>Status</th>
                </tr>
              </thead>
              <tbody>
                {rows.map((m) => (
                  <tr key={`${m.model}-${m.version}`}>
                    <td>{m.model}</td>
                    <td>{m.version}</td>
                    <td>{m.registered}</td>
                    <td><code>{m.git_commit}</code></td>
                    <td><code>{m.weights_sha256}</code></td>
                    <td>{m.metrics.best_val_acc.toFixed(3)}</td>
                    <td>{m.metrics.test_macro_f1.toFixed(3)}</td>
                    <td>{m.note}</td>
                    <td>{m.model === SERVING ? <span className="tag">Serving</span> : <span className="muted">Archived</span>}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </>
  );
}