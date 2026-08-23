import { ParticlePriceNetwork } from "../components/visual/ParticlePriceNetwork";
import { Sparkline } from "../components/charts/Sparkline";
import { volatilitySeries } from "../data/fixtures";

interface LandingPageProps { onEnter: () => void; }

export function LandingPage({ onEnter }: LandingPageProps) {
  return (
    <main className="landing-page">
      <div className="landing-ambient landing-ambient-blue" aria-hidden="true" />
      <div className="landing-ambient landing-ambient-gold" aria-hidden="true" />
      <ParticlePriceNetwork />

      <section className="capability-card glass-panel" aria-label="Core capabilities">
        <div><span className="capability-icon violet">⌁</span><span>Adaptive router</span></div>
        <div><span className="capability-icon blue">◉</span><span>Risk-aware policy</span></div>
        <div><span className="capability-icon gold">✣</span><span>Cold-start ready</span></div>
      </section>

      <section className="hero-identity" aria-labelledby="hero-title">
        <p className="hero-kicker">MULTI-EXPERT MARKET INTELLIGENCE</p>
        <h1 id="hero-title" className="quant-wordmark">QUANT<span>AI</span></h1>
        <p className="intelligence-label">INTELLIGENCE</p>
        <div className="hero-divider" aria-hidden="true"><span /></div>
        <p className="hero-tagline">AI THAT <strong>UNDERSTANDS</strong> MARKETS</p>
      </section>

      <section className="volatility-card glass-panel" aria-label="Simulated market volatility">
        <p>SIMULATED SIGNAL</p>
        <strong>Market volatility</strong>
        <Sparkline values={volatilitySeries} tone="gold" width={230} height={55} label="Simulated market volatility" />
        <div className="live-card-meta"><span className="data">10.8%</span><span>ANNUALIZED</span></div>
      </section>

      <button className="dashboard-entry glass-panel" onClick={onEnter} aria-label="Enter QuantAI research dashboard">
        <span className="entry-domain">app.quantai.local</span>
        <span className="entry-label">ENTER RESEARCH DASHBOARD</span>
      </button>

      <p className="landing-footnote">RESEARCH SYSTEM · NOT INVESTMENT ADVICE</p>
    </main>
  );
}
