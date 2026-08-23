import { useEffect, useState } from "react";
import { DashboardShell, type DashboardPage } from "./DashboardShell";
import { LandingPage } from "../pages/LandingPage";
import { fetchSystemStatus, type ApiConnection } from "../api/client";

function pathToPage(path: string): DashboardPage {
  const page = path.split("/").filter(Boolean).at(-1);
  if (page === "router" || page === "experts" || page === "risk" || page === "rl") return page;
  return "portfolio";
}

export function App() {
  const [path, setPath] = useState(window.location.pathname);
  const [apiConnection, setApiConnection] = useState<ApiConnection>({ state: "checking" });

  useEffect(() => {
    const onPopState = () => setPath(window.location.pathname);
    window.addEventListener("popstate", onPopState);
    return () => window.removeEventListener("popstate", onPopState);
  }, []);

  useEffect(() => {
    if (!path.startsWith("/dashboard")) return;
    const controller = new AbortController();
    setApiConnection({ state: "checking" });
    fetchSystemStatus(controller.signal)
      .then((system) => setApiConnection({ state: "connected", system }))
      .catch(() => {
        if (!controller.signal.aborted) setApiConnection({ state: "unavailable" });
      });
    return () => controller.abort();
  }, [path]);

  const navigate = (next: string) => {
    window.history.pushState({}, "", next);
    setPath(next);
    window.scrollTo({ top: 0, behavior: "smooth" });
  };

  if (!path.startsWith("/dashboard")) {
    return <LandingPage onEnter={() => navigate("/dashboard/portfolio")} />;
  }

  return <DashboardShell apiConnection={apiConnection} activePage={pathToPage(path)} onNavigate={(page) => navigate(`/dashboard/${page}`)} onExit={() => navigate("/")} />;
}
