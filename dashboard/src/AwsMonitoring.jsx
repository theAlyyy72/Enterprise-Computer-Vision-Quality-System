const LATENCY = [
  ["Edge: M3 laptop, PyTorch MPS", "5.5 ms"],
  ["Edge: M3 laptop, PyTorch CPU", "7.8 ms"],
  ["Cloud: SageMaker Serverless, client side (warm)", "509 ms mean, 577 ms p95"],
  ["Cloud: cold start", "5.4 s"],
];

const DRIFT = [
  ["Normal traffic", "0.00", "0.996", "OK"],
  ["Blurred traffic", "0.85", "0.673", "ALARM"],
];

export default function AwsMonitoring() {
  return (
    <>
      <header>
        <h1>AWS monitoring</h1>
        <p>Recorded measurements from the SageMaker deployment (December 2026)</p>
      </header>

     <section className="card">
        <h2>About these numbers</h2>
        <p className="muted">
          The SageMaker endpoint and its CloudWatch dashboard were torn down after testing to avoid cost,
          so everything below is a recorded measurement from the deployment, not live data. Redeploy with{" "}
          <code>python src/cloud.py deploy</code> and <code>python src/monitor.py dashboard</code>.
        </p>
      </section>

      <section className="panels">
        <div className="card">
          <h2>Edge vs cloud latency</h2>
          <table className="table">
            <tbody>
              {LATENCY.map(([where, value]) => (
                <tr key={where}><td>{where}</td><td><strong>{value}</strong></td></tr>
              ))}
            </tbody>
          </table>
        </div>
        <div className="card">
          <h2>Drift alarm test</h2>
          <table className="table">
            <thead><tr><th>Traffic</th><th>REVIEW rate</th><th>Mean conf.</th><th>Alarm</th></tr></thead>
            <tbody>
              {DRIFT.map((row) => (
                <tr key={row[0]}>{row.map((cell, i) => <td key={i}>{cell}</td>)}</tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </>
  );
}