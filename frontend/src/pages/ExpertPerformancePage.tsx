import { PageIntro } from "../components/dashboard/PageIntro";
import { GlassPanel } from "../components/ui/GlassPanel";
import { MetricCard } from "../components/ui/MetricCard";
import { PanelHeader } from "../components/ui/PanelHeader";
import { expertMetrics } from "../data/fixtures";

const models = [...new Set(expertMetrics.map((metric) => metric.model))];
const regimes = ["TREND", "RANGE", "STRESS"] as const;

function lossColor(value: number) {
  const normalized = Math.max(0, Math.min(1, (value - .075) / .055));
  return `rgba(${Math.round(78 + normalized * 164)},${Math.round(158 + normalized * 11)},${Math.round(240 - normalized * 180)},${.14 + normalized * .18})`;
}

export function ExpertPerformancePage() {
  return (
    <div>
      <PageIntro eyebrow="OFFLINE EVALUATION / 03" title="Expert Performance" description="Out-of-fold performance only. All experts run here offline to produce router labels; this is not the online execution path." aside={<span className="status-pill">OOF · SIMULATED</span>} />
      <section className="metrics-grid">
        <MetricCard label="Walk-forward folds" value="57" detail="PURGED · 20D · EMBARGO 5D" />
        <MetricCard label="Asset folds" value="5" detail="WHOLE-ASSET HOLDOUT" />
        <MetricCard label="OOF predictions" value="148,320" detail="VERSIONED LINEAGE" />
        <MetricCard label="Best conditional" value="TCN" delta="TREND" tone="gold" detail="NOT A GLOBAL WINNER" />
      </section>

      <div className="dashboard-grid grid-2">
        <GlassPanel className="panel expert-matrix-panel">
          <PanelHeader eyebrow="HUBER LOSS BY REGIME" title="Conditional Performance Matrix" action={<select className="panel-select" aria-label="Forecast horizon"><option>HORIZON · 5D</option></select>} />
          <div className="performance-matrix">
            <div />{regimes.map((regime) => <strong key={regime}>{regime}</strong>)}
            {models.flatMap((model) => [<strong className="matrix-model data" key={`${model}-label`}>{model}</strong>, ...regimes.map((regime) => {
              const metric = expertMetrics.find((item) => item.model === model && item.regime === regime)!;
              const best = metric.huberLoss === Math.min(...expertMetrics.filter((item) => item.regime === regime).map((item) => item.huberLoss));
              return <div className={`matrix-cell ${best ? "best-cell" : ""}`} style={{ background: lossColor(metric.huberLoss) }} key={`${model}-${regime}`}><span className="data">{metric.huberLoss.toFixed(3)}</span>{best && <small>BEST</small>}</div>;
            })])}
          </div>
          <div className="matrix-scale"><span>LOW LOSS</span><i/><span>HIGH LOSS</span></div>
        </GlassPanel>

        <GlassPanel className="panel">
          <PanelHeader eyebrow="CALIBRATION" title="P(UP) Reliability" action={<span className="data">BRIER · 0.176</span>} />
          <div className="calibration-chart">
            <svg viewBox="0 0 300 230" role="img" aria-label="Simulated probability calibration curve">
              {[40,80,120,160,200].map((point) => <line key={point} x1="35" x2="285" y1={point} y2={point} stroke="rgba(155,163,176,.09)" />)}
              <line x1="35" y1="205" x2="280" y2="20" stroke="rgba(155,163,176,.28)" strokeDasharray="4 5" />
              <path d="M35 204 C75 181 98 165 132 143 S196 94 280 30" fill="none" stroke="url(#calibration-gradient)" strokeWidth="2" />
              <defs><linearGradient id="calibration-gradient"><stop stopColor="#4E9EF0"/><stop offset="1" stopColor="#B39DFF"/></linearGradient></defs>
              {[35,82,132,184,232,280].map((x,index) => <circle key={x} cx={x} cy={[204,174,143,105,72,30][index]} r="3" fill="#B39DFF" />)}
            </svg>
            <div className="calibration-labels"><span>OBSERVED FREQUENCY</span><span>PREDICTED PROBABILITY</span></div>
          </div>
        </GlassPanel>
      </div>

      <GlassPanel className="panel">
        <PanelHeader eyebrow="MODEL ECONOMICS" title="Accuracy, Latency & Compute" action={<span>FOLD time_056 · asset_004</span>} />
        <div className="table-scroll"><table className="data-table"><thead><tr><th>Expert</th><th>Huber</th><th>Brier</th><th>Latency</th><th>Compute</th><th>Training cutoff</th><th>Artifact</th></tr></thead>
          <tbody>{models.map((model) => { const row = expertMetrics.find((metric) => metric.model === model)!; return <tr key={model}><td className="data">{model}</td><td className="data">{row.huberLoss.toFixed(3)}</td><td className="data">{row.brierLoss.toFixed(3)}</td><td className="data">{row.latencyMs.toFixed(1)}ms</td><td className="data">{row.computeCost.toFixed(1)}×</td><td className="data">2025-12-31</td><td><span className="tag gold-tag">DEFERRED</span></td></tr>; })}</tbody>
        </table></div>
      </GlassPanel>
    </div>
  );
}
