import { PageIntro } from "../components/dashboard/PageIntro";
import { GlassPanel } from "../components/ui/GlassPanel";
import { MetricCard } from "../components/ui/MetricCard";
import { PanelHeader } from "../components/ui/PanelHeader";
import { covariance, shieldEvents } from "../data/fixtures";

const symbols = ["SPY", "TLT", "GLD", "XLK", "NEW"];

function heatColor(value: number) {
  if (value < 0) return `rgba(78,158,240,${.12 + Math.abs(value) * .32})`;
  return `rgba(242,169,60,${.08 + value * .3})`;
}

export function RiskMonitorPage() {
  return (
    <div>
      <PageIntro eyebrow="PORTFOLIO SAFETY / 04" title="Risk Monitor" description="Causal covariance, dynamic risk budget and final action projection are inspectable as separate contracts." aside={<span className="status-pill">NORMAL REGIME</span>} />
      <section className="metrics-grid">
        <MetricCard label="Portfolio volatility" value="10.8%" delta="−1.2%" tone="positive" detail="TARGET · 12.0%" />
        <MetricCard label="Current drawdown" value="−3.4%" delta="SOFT 10%" tone="gold" detail="PEAK NAV · $1.33M" />
        <MetricCard label="Risk budget" value="72%" delta="ACTIVE" tone="gold" detail="MIN OF 3 MULTIPLIERS" />
        <MetricCard label="Min eigenvalue" value="0.0052" delta="PSD" tone="positive" detail="AFTER PROJECTION" />
      </section>

      <div className="dashboard-grid grid-equal">
        <GlassPanel className="panel covariance-panel">
          <PanelHeader eyebrow="DEPENDENCE STRUCTURE" title="Correlation Matrix" action={<span className="data">PAIRWISE · SHRUNK</span>} />
          <div className="heatmap-grid" style={{ gridTemplateColumns: `52px repeat(${symbols.length},1fr)` }}>
            <div />{symbols.map((symbol) => <strong key={`h-${symbol}`} className="data">{symbol}</strong>)}
            {covariance.flatMap((row, rowIndex) => [<strong key={`r-${symbols[rowIndex]}`} className="data">{symbols[rowIndex]}</strong>, ...row.map((value, columnIndex) => <div key={`${rowIndex}-${columnIndex}`} className="heat-cell data" style={{ background: heatColor(value) }}><span>{value.toFixed(2)}</span></div>)])}
          </div>
          <div className="heat-legend"><span>NEGATIVE</span><i/><span>POSITIVE</span></div>
        </GlassPanel>

        <GlassPanel className="panel risk-engine-panel">
          <PanelHeader eyebrow="COLD-START ESTIMATOR" title="Factor-Prior Shrinkage" action={<span className="tag gold-tag">NEW · N=10</span>} />
          <div className="risk-formula"><span>Σ</span><div><small>POSTERIOR COVARIANCE</small><strong>PAIRWISE + FACTOR PRIOR</strong></div></div>
          <div className="risk-bars">
            {[
              ["LOCAL SAMPLE", 14, "10 obs"], ["SECTOR / BETA PRIOR", 86, "prior weight"], ["PSD CONFIDENCE", 100, "λmin 0.0052"], ["LIQUIDITY CAP", 25, "5% trade"],
            ].map(([label, value, detail]) => <div key={label as string}><header><span>{label}</span><span className="data">{detail}</span></header><div><i style={{ width: `${value}%` }}/></div></div>)}
          </div>
          <div className="risk-budget-stack"><span>VOL TARGET<strong className="data">1.00</strong></span><span>DRAWDOWN<strong className="data">1.00</strong></span><span>REGIME<strong className="data">0.72</strong></span><i>MIN</i><span className="final-budget">BUDGET<strong className="data">0.72</strong></span></div>
        </GlassPanel>
      </div>

      <GlassPanel className="panel shield-log-panel" gradient>
        <PanelHeader eyebrow="FINAL SAFETY BOUNDARY" title="Risk Shield Intervention Log" action={<span className="data gold">PRE → POST PROJECTION</span>} />
        <div className="table-scroll"><table className="data-table"><thead><tr><th>Time</th><th>Asset</th><th>Constraint</th><th>Proposed</th><th>Executed</th><th>Adjustment</th><th>Status</th></tr></thead>
          <tbody>{shieldEvents.map((event) => <tr key={`${event.time}-${event.symbol}`}><td className="data muted">{event.time}</td><td className="data">{event.symbol}</td><td>{event.constraint}</td><td className="data">{(event.proposed * 100).toFixed(1)}%</td><td className="data">{(event.executed * 100).toFixed(1)}%</td><td className="data gold">{((event.executed-event.proposed)*100).toFixed(1)}%</td><td><span className={`tag ${event.status !== "PASSED" ? "gold-tag" : ""}`}>{event.status}</span></td></tr>)}</tbody>
        </table></div>
        <footer className="shield-footer"><span>HARD POST-SHIELD VIOLATIONS</span><strong className="data positive">0</strong><span>RELAXED CONSTRAINTS</span><strong className="data">NONE</strong><span>SOLVER</span><strong className="data">SLSQP / OPTIMAL</strong></footer>
      </GlassPanel>
    </div>
  );
}
