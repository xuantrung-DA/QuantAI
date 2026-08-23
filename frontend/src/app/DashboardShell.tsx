import { ExpertPerformancePage } from "../pages/ExpertPerformancePage";
import { PortfolioPage } from "../pages/PortfolioPage";
import { RiskMonitorPage } from "../pages/RiskMonitorPage";
import { RLDiagnosticsPage } from "../pages/RLDiagnosticsPage";
import { RouterInspectorPage } from "../pages/RouterInspectorPage";
import type { ApiConnection } from "../api/client";

export type DashboardPage = "portfolio" | "router" | "experts" | "risk" | "rl";

interface DashboardShellProps {
  activePage: DashboardPage;
  onNavigate: (page: DashboardPage) => void;
  onExit: () => void;
  apiConnection: ApiConnection;
}

const navItems: Array<{ id: DashboardPage; label: string; icon: string }> = [
  { id: "portfolio", label: "Portfolio", icon: "◫" },
  { id: "router", label: "Router Inspector", icon: "⌁" },
  { id: "experts", label: "Expert Performance", icon: "◇" },
  { id: "risk", label: "Risk Monitor", icon: "◎" },
  { id: "rl", label: "RL Diagnostics", icon: "◈" },
];

const pageComponents: Record<DashboardPage, () => React.JSX.Element> = {
  portfolio: PortfolioPage,
  router: RouterInspectorPage,
  experts: ExpertPerformancePage,
  risk: RiskMonitorPage,
  rl: RLDiagnosticsPage,
};

function PipelineStepper() {
  const stages = ["FEATURES", "ROUTER", "EXPERT", "RISK", "POLICY", "SHIELD"];
  return (
    <section className="pipeline-stepper" aria-label="QuantAI processing pipeline">
      <svg viewBox="0 0 1000 58" preserveAspectRatio="none" aria-hidden="true">
        <defs>
          <linearGradient id="route-gradient"><stop stopColor="#4E9EF0"/><stop offset=".52" stopColor="#8B7FE8"/><stop offset="1" stopColor="#F2A93C"/></linearGradient>
        </defs>
        <path d="M38 29 C110 4 178 54 250 29 S390 4 462 29 S602 54 674 29 S818 4 962 29" fill="none" stroke="url(#route-gradient)" strokeOpacity=".52" strokeWidth="1.2" vectorEffect="non-scaling-stroke" />
      </svg>
      <div className="pipeline-stages">
        {stages.map((stage, index) => <div key={stage} className="pipeline-stage"><span className={index === stages.length - 1 ? "gold-node" : ""}>{index + 1}</span><small>{stage}</small></div>)}
      </div>
    </section>
  );
}

export function DashboardShell({ activePage, onNavigate, onExit, apiConnection }: DashboardShellProps) {
  const Page = pageComponents[activePage];
  const apiConnected = apiConnection.state === "connected";
  const modelActive = apiConnected && apiConnection.system.registry_status === "active";
  const apiLabel = apiConnection.state === "checking" ? "API CHECKING" : apiConnected ? "API CONNECTED" : "API OFFLINE";
  return (
    <div className="dashboard-shell">
      <aside className="dashboard-sidebar">
        <button className="sidebar-brand" onClick={onExit} aria-label="Return to QuantAI landing">
          <span className="sidebar-mark">Q</span>
          <span><strong>QUANT<span>AI</span></strong><small>INTELLIGENCE</small></span>
        </button>
        <nav aria-label="Dashboard navigation">
          {navItems.map((item) => (
            <button key={item.id} className={`nav-item ${activePage === item.id ? "active" : ""}`} onClick={() => onNavigate(item.id)} aria-current={activePage === item.id ? "page" : undefined}>
              <span className="nav-icon">{item.icon}</span><span className="nav-label" data-short={item.id === "portfolio" ? "Portfolio" : item.id === "router" ? "Router" : item.id === "experts" ? "Experts" : item.id === "risk" ? "Risk" : "RL"}>{item.label}</span>
            </button>
          ))}
          <button className="nav-item disabled" disabled><span className="nav-icon">≋</span><span>Orders</span><small>SOON</small></button>
        </nav>
        <div className="sidebar-system">
          <div><span className={`system-dot ${apiConnected ? "" : "muted-dot"}`}/><span>{apiLabel}</span></div>
          <div><span className="system-dot gold-dot"/><span>{modelActive ? "MODEL ACTIVE" : "NO PROMOTED MODEL"}</span></div>
          <p>Research build<br/><span className="data">v0.5.0</span></p>
        </div>
      </aside>

      <div className="dashboard-main">
        <header className="dashboard-topbar">
          <div className="mobile-brand">QUANT<span>AI</span></div>
          <PipelineStepper />
          <div className="topbar-meta">
            <span className="status-pill">SIMULATED · {apiConnected ? modelActive ? "RESEARCH API" : "API NO MODEL" : "LOCAL"}</span>
            <div className="as-of"><small>AS OF</small><span className="data">2026-08-18 20:00 UTC</span></div>
          </div>
        </header>
        <main className="dashboard-content"><Page /></main>
      </div>
    </div>
  );
}
