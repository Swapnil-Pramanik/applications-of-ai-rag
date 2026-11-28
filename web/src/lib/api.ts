// Types mirror api/schemas.py. The API computes everything (titles, footnote
// numbers, algorithm labels, search costs, case studies); this app only draws it.

export type Status = "found" | "partial" | "not_found" | "search_only" | "error";

export type Family = "uninformed" | "informed" | "local";

export interface Passage {
  rank: number;
  title: string;
  source_filename: string;
  page_number: number;
  score: number;
  text: string;
}

export interface Citation {
  number: number;
  title: string;
  source_filename: string;
  page_number: number;
  quote: string;
}

export interface SearchStats {
  nodes_expanded: number;
  max_frontier: number;
  total_nodes: number;
  ms: number;
  goals_found: number | null;
  trace: string[];
}

export interface QueryResponse {
  question: string;
  algorithm: string;
  algorithm_label: string;
  family: Family;
  status: Status;
  claims: { text: string; sources: number[] }[];
  sources: Citation[];
  missing: string | null;
  general_answer: string | null;
  error: string | null;
  search: SearchStats;
  passages: Passage[];
  seconds: number;
}

export interface CaseStudy {
  kind: string;
  label: string;
  question: string;
  expect: string;
}

export interface Source {
  filename: string;
  chunks: number;
  ocr_pages: number;
  guide_status: "pending" | "ready" | "failed";
  guide_error: string | null;
  summary: string | null;
  case_studies: CaseStudy[];
}

export interface Algorithm {
  key: string;
  label: string;
  family: Family;
}

export interface BenchmarkRow {
  setting: string;
  algorithm: string;
  found: number;
  n: number;
  mean_expanded: number;
  mean_frontier: number;
  median_ms: number;
}

export interface Meta {
  llm: string;
  algorithms: Algorithm[];
  max_upload_mb: number;
  benchmark: BenchmarkRow[];
}

export const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

async function call<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${API_URL}${path}`, init);
  } catch {
    throw new Error(`Cannot reach the API at ${API_URL}. Is \`make api\` running?`);
  }
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    const detail = body?.detail;
    throw new Error(typeof detail === "string" ? detail : `Request failed (${response.status})`);
  }
  if (response.status === 204) return undefined as T;
  return response.json() as Promise<T>;
}

export const getMeta = () => call<Meta>("/api/meta");
export const getSources = () => call<Source[]>("/api/sources");

export function addSource(file: File) {
  const form = new FormData();
  form.append("file", file);
  return call<Source>("/api/sources", { method: "POST", body: form });
}

export const removeSource = (filename: string) =>
  call<void>(`/api/sources/${encodeURIComponent(filename)}`, { method: "DELETE" });

export const ask = (question: string, algorithm: string, generate: boolean, sources: string[]) =>
  call<QueryResponse>("/api/query", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ question, algorithm, generate, sources }),
  });
