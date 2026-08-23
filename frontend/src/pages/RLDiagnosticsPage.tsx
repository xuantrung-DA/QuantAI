import { PageIntro } from "../components/dashboard/PageIntro";
import { GlassPanel } from "../components/ui/GlassPanel";
import { MetricCard } from "../components/ui/MetricCard";
import { PanelHeader } from "../components/ui/PanelHeader";
import { forecasts, rewardComponents } from "../data/fixtures";

const actions = [
  ["SPY", .22, .18], ["TLT", .11, .11], ["GLD", .19, .16], ["XLK", .27, .20], ["NEW", .14, .05],
] as const;

export function RLDiagnosticsPage() {
  const reward = rewardComponents.reduce((total, component) => total + component.value, 0);
  return (
    <div>
      <PageIntro eyebrow="POLICY RESEARCH / 05" title="RL Diagnostics" description="The environment is operational, but no RL artifact is trained. Static actions below exist only to verify policy, reward and shield contracts." aside={<span className="untrained-badge">RL UNTRAINED · DEFERRED</span>} />
      <section className="metrics-grid">
        <MetricCard label="Episode reward" value={reward.toFixed(4)} delta="SIMULATED" tone="gold" detail="AFTER ALL PENALTIES" />
        <MetricCard label="Shield intervention" value="0.130 L1" delta="PENALIZED" tone="gold" detail="RAW ACTION NOT FREE" />
        <MetricCard label="Mean takeover" value="38%" delta="SMOOTH" detail="PER-ASSET CONTROL" />
        <MetricCard label="NEW takeover" value="0%" delta="COLD START" tone="gold" detail="CONSERVATIVE POLICY" />
      </section>

      <div className="dashboard-grid grid-equal">
        <GlassPanel className="panel action-panel" gradient>
          <PanelHeader eyebrow="ACTION PROJECTION" title="Raw Policy vs Executed Weights" action={<span>SHIELD ACTIVE</span>} />
          <div className="action-legend"><span><i/>RAW ACTION</span><span><i/>EXECUTED</span></div>
          <div className="action-bars">
            {actions.map(([symbol, raw, executed]) => <div className="action-row" key={symbol}>
              <strong className="data">{symbol}</strong><div className="dual-track"><i style={{ width: `${raw * 300}%` }}/><span style={{ width: `${executed * 300}%` }}/></div><span className="data">{(raw*100).toFixed(0)} → {(executed*100).toFixed(0)}%</span>
            </div>)}
          </div>
          <div className="intervention-callout"><span>SHIELD DISTANCE</span><strong className="data">0.130 L1</strong><p>Raw leverage and liquidity violations are included in reward, even though execution was projected to safety.</p></div>
        </GlassPanel>

        <GlassPanel className="panel reward-panel">
          <PanelHeader eyebrow="REWARD SHAPING" title="Step Decomposition" action={<span className="data">TOTAL · {reward.toFixed(4)}</span>} />
          <div className="reward-bars">
            {rewardComponents.map((component) => <div className="reward-row" key={component.label}><span>{component.label}</span><div><i className={component.kind} style={{ width: `${Math.abs(component.value) / .0084 * 100}%` }}/></div><strong className={`data ${component.kind === "gain" ? "positive" : "gold"}`}>{component.value > 0 ? "+" : ""}{component.value.toFixed(4)}</strong></div>)}
          </div>
          <div className="reward-equation data"><span>EXECUTED PNL</span><b>−</b><span>RISK COSTS</span><b>−</b><span>RAW VIOLATIONS</span><b>=</b><strong>{reward.toFixed(4)}</strong></div>
        </GlassPanel>
      </div>

      <GlassPanel className="panel takeover-panel">
        <PanelHeader eyebrow="COLD-START HANDOFF" title="Conservative → RL Takeover" action={<span>SMOOTHSTEP × OOD RELIABILITY</span>} />
        <div className="takeover-grid">
          {forecasts.map((forecast) => {
            const ageProgress = Math.max(0, Math.min(1, (forecast.historyDays - 60) / (252 - 60)));
            const smooth = ageProgress * ageProgress * (3 - 2 * ageProgress);
            const takeover = smooth * Math.exp(-.75 * forecast.oodScore);
            return <article key={forecast.symbol} className={forecast.symbol === "NEW" ? "cold-asset" : ""}><header><strong className="data">{forecast.symbol}</strong><span className="data">{(takeover*100).toFixed(0)}%</span></header><div className="takeover-ring" style={{ "--takeover": `${takeover*360}deg` } as React.CSSProperties}><span className="data">{forecast.historyDays > 999 ? `${(forecast.historyDays/252).toFixed(1)}Y` : `${forecast.historyDays}D`}</span></div><p>{takeover === 0 ? "CONSERVATIVE" : "BLENDED POLICY"}</p><small className="data">OOD {forecast.oodScore.toFixed(2)}</small></article>;
          })}
        </div>
      </GlassPanel>
    </div>
  );
}
