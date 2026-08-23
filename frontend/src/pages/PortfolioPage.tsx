import { Sparkline } from "../components/charts/Sparkline";
import { PageIntro } from "../components/dashboard/PageIntro";
import { GlassPanel } from "../components/ui/GlassPanel";
import { MetricCard } from "../components/ui/MetricCard";
import { PanelHeader } from "../components/ui/PanelHeader";
import { holdings, navSeries, snapshot } from "../data/fixtures";

const formatCurrency = (value: number) => new Intl.NumberFormat("en-US", { style: "currency", currency: "USD", maximumFractionDigits: 0 }).format(value);
const pct = (value: number) => `${(value * 100).toFixed(1)}%`;

export function PortfolioPage() {
  return (
    <div>
      <PageIntro eyebrow="OPERATING VIEW / 01" title="Portfolio Overview" description="Target allocation, realized exposure and risk budget after the final action projection." aside={<span className="status-pill">SHIELD ACTIVE</span>} />
      <section className="metrics-grid" aria-label="Portfolio summary">
        <MetricCard label="Net asset value" value={formatCurrency(snapshot.nav)} delta="+0.66%" tone="positive" detail="SIMULATED MARK-TO-MARKET" />
        <MetricCard label="Daily P&L" value={formatCurrency(snapshot.dailyPnl)} delta="+$8.4K" tone="positive" detail="AFTER ESTIMATED COSTS" />
        <MetricCard label="Risk budget" value={pct(snapshot.riskBudget)} delta="NORMAL" tone="gold" detail="VOL · DRAWDOWN · REGIME" />
        <MetricCard label="Cash reserve" value={pct(snapshot.cashWeight)} delta="+2.0%" detail="ABOVE MINIMUM CASH" />
      </section>

      <div className="dashboard-grid grid-2">
        <GlassPanel className="panel portfolio-chart-panel" gradient>
          <PanelHeader eyebrow="EQUITY CURVE" title="NAV & Drawdown" action={<span className="data">YTD · +28.4%</span>} />
          <div className="nav-chart-wrap">
            <Sparkline values={navSeries} width={900} height={260} fill label="Simulated portfolio net asset value" />
            <div className="chart-axis"><span>JAN</span><span>MAR</span><span>MAY</span><span>JUL</span><span>AUG</span></div>
          </div>
          <div className="chart-footer"><span>ANNUALIZED VOL <strong className="data">10.8%</strong></span><span>MAX DRAWDOWN <strong className="data gold">−7.2%</strong></span><span>SHARPE <strong className="data">1.42</strong></span></div>
        </GlassPanel>

        <GlassPanel className="panel">
          <PanelHeader eyebrow="EXECUTED EXPOSURE" title="Allocation Map" action={<span className="data">82% DEPLOYED</span>} />
          <div className="allocation-list">
            {holdings.map((holding, index) => (
              <div className="allocation-row" key={holding.symbol}>
                <div><strong className="data">{holding.symbol}</strong><span>{pct(holding.weight)}</span></div>
                <div className="allocation-track"><span style={{ width: `${holding.weight * 360}%`, opacity: 1 - index * .08 }} /></div>
              </div>
            ))}
            <div className="allocation-row cash-row"><div><strong className="data">CASH</strong><span>{pct(snapshot.cashWeight)}</span></div><div className="allocation-track"><span style={{ width: `${snapshot.cashWeight * 360}%` }} /></div></div>
          </div>
          <div className="allocation-legend"><span><i className="legend-blue"/>RISK ASSETS</span><span><i className="legend-gold"/>CASH / DEFENSE</span></div>
        </GlassPanel>
      </div>

      <GlassPanel className="panel positions-panel">
        <PanelHeader eyebrow="POSITION BOOK" title="Current vs Target Weights" action={<span>POST-SHIELD EXECUTION</span>} />
        <div className="table-scroll">
          <table className="data-table">
            <thead><tr><th>Asset</th><th>State</th><th>Current</th><th>Target</th><th>Drift</th><th>Daily P&amp;L</th><th>Volatility</th><th>Action</th></tr></thead>
            <tbody>{holdings.map((holding) => {
              const drift = holding.targetWeight - holding.weight;
              return <tr key={holding.symbol}>
                <td className="symbol-cell"><strong>{holding.symbol}</strong><span>{holding.name}</span></td>
                <td><span className={`tag ${holding.status !== "MATURE" ? "gold-tag" : ""}`}>{holding.status}</span></td>
                <td className="data">{pct(holding.weight)}</td><td className="data">{pct(holding.targetWeight)}</td>
                <td className={`data ${drift >= 0 ? "positive" : "negative"}`}>{drift >= 0 ? "+" : ""}{pct(drift)}</td>
                <td className={`data ${holding.pnl >= 0 ? "positive" : "negative"}`}>{holding.pnl >= 0 ? "+" : ""}{pct(holding.pnl)}</td>
                <td className="data">{pct(holding.volatility)}</td>
                <td><span className="action-label">{Math.abs(drift) < .005 ? "HOLD" : drift > 0 ? "BUY" : "TRIM"}</span></td>
              </tr>;
            })}</tbody>
          </table>
        </div>
      </GlassPanel>
    </div>
  );
}
