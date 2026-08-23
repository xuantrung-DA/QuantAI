import { PageIntro } from "../components/dashboard/PageIntro";
import { GlassPanel } from "../components/ui/GlassPanel";
import { MetricCard } from "../components/ui/MetricCard";
import { PanelHeader } from "../components/ui/PanelHeader";
import { routerCandidates, routerFeatures } from "../data/fixtures";

export function RouterInspectorPage() {
  const selected = routerCandidates.find((candidate) => candidate.selected)!;
  return (
    <div>
      <PageIntro eyebrow="CONDITIONAL COMPUTE / 02" title="Router Inspector" description="Eligibility and expected-loss routing happen before expert loading. Exactly one predictor is executed for this request." aside={<span className="route-proof">1 OF 5 EXPERTS EXECUTED</span>} />
      <section className="metrics-grid">
        <MetricCard label="Asset / horizon" value="NEW · H5" detail="PSEUDO-IPO · 10 VISIBLE DAYS" />
        <MetricCard label="Selected expert" value={selected.modelId} delta="TOP-1" tone="gold" detail="MODEL NOT LOADED IN THIS DEMO" />
        <MetricCard label="OOD distance" value="0.81" delta="ELEVATED" tone="gold" detail="SECTOR PRIOR · 5 PEERS" />
        <MetricCard label="Route latency" value="0.42 ms" delta="PRE-LOAD" detail="CONTEXT + ELIGIBILITY" />
      </section>

      <GlassPanel className="panel router-flow-panel" gradient>
        <PanelHeader eyebrow="REQUEST TRACE" title="Causal Hard Route" action={<span className="data gold">TRACE #QA-0818-1442</span>} />
        <div className="router-flow">
          {[
            ["DATA", "10 DAYS", "SHORT HISTORY"], ["PRIOR", "SECTOR", "SHRINKAGE"], ["ELIGIBLE", "2 / 5", "FILTERED"], ["SELECT", "LIGHTGBM", "SCORE 0.097"], ["LOAD", "ONE", "CONDITIONAL"],
          ].map(([label, value, sub], index) => <div className={`route-stage ${index === 3 ? "selected-stage" : ""}`} key={label}><small>{label}</small><strong className="data">{value}</strong><span>{sub}</span>{index < 4 && <i aria-hidden="true"/>}</div>)}
        </div>
      </GlassPanel>

      <div className="dashboard-grid grid-2">
        <GlassPanel className="panel" gradient>
          <PanelHeader eyebrow="CANDIDATE LOSS" title="Cost-aware Expert Ranking" action={<span>LOWER IS BETTER</span>} />
          <div className="table-scroll"><table className="data-table router-table">
            <thead><tr><th>Expert</th><th>Eligible</th><th>E[Loss]</th><th>Uncertainty</th><th>Latency</th><th>Compute</th><th>Total</th></tr></thead>
            <tbody>{routerCandidates.map((candidate) => <tr className={candidate.selected ? "selected-row" : !candidate.eligible ? "ineligible-row" : ""} key={candidate.modelId}>
              <td><strong className="data">{candidate.modelId}</strong>{candidate.selected && <span className="selected-badge">SELECTED</span>}</td>
              <td><span className={`eligibility-dot ${candidate.eligible ? "eligible" : ""}`}/>{candidate.eligible ? "YES" : "NO"}</td>
              <td className="data">{candidate.expectedLoss.toFixed(3)}</td><td className="data">{candidate.uncertainty.toFixed(3)}</td>
              <td className="data">{candidate.latencyMs.toFixed(1)}ms</td><td className="data">{candidate.computeCost.toFixed(1)}</td><td className="data">{candidate.score.toFixed(3)}</td>
            </tr>)}</tbody>
          </table></div>
          <p className="panel-note">Deep experts are ineligible because the visible history is shorter than their sequence lookback. Their displayed values are offline OOF diagnostics—not online inference.</p>
        </GlassPanel>

        <GlassPanel className="panel">
          <PanelHeader eyebrow="RELIABILITY-AWARE INPUT" title="Posterior Context" action={<span className="tag gold-tag">PRIOR-BACKED</span>} />
          <div className="posterior-list">
            {routerFeatures.map((feature) => <div className="posterior-row" key={feature.name}>
              <div><strong>{feature.name}</strong><span className="data">μ {feature.mean.toFixed(3)} · σ {feature.std.toFixed(3)}</span></div>
              <div className="reliability-meter" title={`${(feature.ownWeight * 100).toFixed(0)}% own-data weight`}><span style={{ width: `${feature.ownWeight * 100}%` }}/></div>
              <div className="data posterior-n">N {feature.effectiveN}<small>{feature.missing ? "PRIOR" : `${(feature.ownWeight * 100).toFixed(0)}% OWN`}</small></div>
            </div>)}
          </div>
          <div className="peer-strip"><span>PEER GROUP</span><strong>US · EQUITY · UNKNOWN SECTOR</strong><span className="data">SPY · XLK · QQQ · IWM · DIA</span></div>
        </GlassPanel>
      </div>
    </div>
  );
}
