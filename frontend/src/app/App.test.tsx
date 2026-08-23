import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { App } from "./App";

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  window.history.replaceState({}, "", "/");
});

describe("QuantAI application", () => {
  it("renders the cinematic landing with honest simulated labeling", () => {
    window.history.replaceState({}, "", "/");
    render(<App />);
    expect(screen.getByRole("heading", { name: /quantai/i })).toBeInTheDocument();
    expect(screen.getByText("Adaptive router")).toBeInTheDocument();
    expect(screen.getByText("SIMULATED SIGNAL")).toBeInTheDocument();
    const motion = screen.getByRole("button", { name: /disable particle network animation/i });
    expect(motion).toHaveAttribute("aria-pressed", "true");
    fireEvent.click(motion);
    expect(screen.getByRole("button", { name: /enable particle network animation/i })).toHaveAttribute("aria-pressed", "false");
  });

  it("enters the dashboard and exposes the five research screens", () => {
    render(<App />);
    fireEvent.click(screen.getByRole("button", { name: /enter quantai research dashboard/i }));
    expect(screen.getByRole("heading", { name: "Portfolio Overview" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /router inspector/i })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /expert performance/i })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /risk monitor/i })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /rl diagnostics/i })).toBeInTheDocument();
  });

  it("states conditional compute explicitly in Router Inspector", () => {
    window.history.replaceState({}, "", "/dashboard/router");
    render(<App />);
    expect(screen.getByText("1 OF 5 EXPERTS EXECUTED")).toBeInTheDocument();
    expect(screen.getByText("Causal Hard Route")).toBeInTheDocument();
  });

  it("does not claim that an RL model is trained", () => {
    window.history.replaceState({}, "", "/dashboard/rl");
    render(<App />);
    expect(screen.getByText("RL UNTRAINED · DEFERRED")).toBeInTheDocument();
    expect(screen.getByText("Conservative → RL Takeover")).toBeInTheDocument();
  });

  it("integrates API system status without relabeling simulated dashboard data", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue({
      ok: true,
      json: async () => ({
        status: "research_no_promoted_model",
        data_mode: "research",
        registry_status: "unavailable",
        registry_version: null,
        time_final_accessed: false,
        performance_data: "artifact_backed_research_only",
        frontend_simulation_must_be_labeled: true,
      }),
    }));
    window.history.replaceState({}, "", "/dashboard/portfolio");
    render(<App />);
    await waitFor(() => expect(screen.getByText("SIMULATED · API NO MODEL")).toBeInTheDocument());
    expect(screen.getByText("API CONNECTED")).toBeInTheDocument();
    expect(screen.getByText("NO PROMOTED MODEL")).toBeInTheDocument();
  });
});
