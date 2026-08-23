export interface SystemStatus {
  status: "operational_research" | "research_no_promoted_model";
  data_mode: "research";
  registry_status: "active" | "unavailable";
  registry_version: string | null;
  time_final_accessed: false;
  performance_data: "artifact_backed_research_only";
  frontend_simulation_must_be_labeled: true;
}

export type ApiConnection =
  | { state: "checking" }
  | { state: "unavailable" }
  | { state: "connected"; system: SystemStatus };

const apiBaseUrl = (import.meta.env.VITE_API_BASE_URL ?? "http://127.0.0.1:8000").replace(/\/$/, "");

export async function fetchSystemStatus(signal?: AbortSignal): Promise<SystemStatus> {
  const response = await fetch(`${apiBaseUrl}/v1/system/status`, {
    method: "GET",
    headers: { Accept: "application/json" },
    signal,
  });
  if (!response.ok) throw new Error(`QuantAI API status failed: ${response.status}`);
  return (await response.json()) as SystemStatus;
}
