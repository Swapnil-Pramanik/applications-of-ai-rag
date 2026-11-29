// Types mirror api/schemas.py. The API computes everything (titles, footnote
// numbers, strategy labels, step timings, case studies); this app only draws it.

export type Status = "found" | "partial" | "not_found" | "retrieval_only" | "error";

export type Family = "uninformed" | "informed" | "reranked";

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

export interface Fallback {
  first_status: "partial" | "not_found";
  passages_read: number;
  total_passages: number;
  truncated: boolean;
  seconds: number;
  used: boolean;
  error: string | null;
}

export interface QueryResponse {
  question: string;
  strategy: string;
  strategy_label: string;
  family: Family;
  family_label: string;
  status: Status;
  answered_from: "passages" | "document" | null;
  // kind: how to lay the block out; consecutive bullet/numbered blocks form one list.
  // A "chart" block is a Markdown table drawn as `chart_type` (checked against the sources by the API).
  claims: {
    kind: "paragraph" | "heading" | "bullet" | "numbered" | "table" | "chart";
    text: string;
    sources: number[];
    chart_type: "bar" | "line" | "pie" | null;
  }[];
  sources: Citation[];
  missing: string | null;
  calculations: { name: string; expression: string; value: string }[];
  error: string | null;
  retrieval_seconds: number;
  answer_seconds: number;
  fallback: Fallback | null;
  passages: Passage[];
  seconds: number;
  waited_seconds: number; // rate-limit wait, not included in seconds
  standalone_question: string;
  search_queries: string[];
  plan_seconds: number;
  plan_cached: boolean;
  strategy_seconds: number; // retrieve + answer + whole-document read
}

export interface Exchange {
  question: string;
  answer: string;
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
  figures: number; // charts and diagrams read by the vision model
  guide_status: "pending" | "ready" | "failed";
  guide_error: string | null;
  summary: string | null;
  case_studies: CaseStudy[];
}

export interface Strategy {
  key: string;
  label: string;
  family: Family;
  family_label: string;
  blurb: string;
}

export interface BenchmarkRow {
  strategy: string;
  recall_at_5: number;
  mrr_at_10: number;
  n_questions: number;
}

export interface Meta {
  llm: string;
  strategies: Strategy[];
  default_strategy: string;
  max_upload_mb: number;
  fallback_max_chars: number;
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

export interface UploadProgress {
  stage: "receiving" | "reading" | "ocr" | "figures" | "loading_models" | "indexing" | "finishing";
  done: number;
  total: number;
}

/**
 * Upload a file and report progress. `onBytes(fraction)` follows the bytes going up
 * (XHR, since fetch cannot report upload progress); `onServer(progress)` follows the
 * slow part on the server (reading pages, indexing passages), polled while the
 * request is open.
 */
export function addSource(
  file: File,
  onBytes: (fraction: number) => void = () => undefined,
  onServer: (progress: UploadProgress) => void = () => undefined,
): Promise<Source> {
  const uploadId = Math.random().toString(36).slice(2) + Date.now().toString(36);
  const form = new FormData();
  form.append("file", file);

  let polling = true;
  const poll = async () => {
    while (polling) {
      await new Promise((r) => setTimeout(r, 350));
      if (!polling) break;
      try {
        const response = await fetch(`${API_URL}/api/uploads/${uploadId}`);
        if (response.ok) onServer((await response.json()) as UploadProgress);
      } catch {
        // A missed poll only delays the bar; the upload itself reports errors.
      }
    }
  };

  return new Promise<Source>((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", `${API_URL}/api/sources?upload_id=${uploadId}`);
    xhr.upload.onprogress = (e) => {
      if (e.lengthComputable) onBytes(e.loaded / e.total);
    };
    xhr.upload.onload = () => {
      onBytes(1);
      void poll();
    };
    xhr.onload = () => {
      polling = false;
      let body: unknown = null;
      try {
        body = JSON.parse(xhr.responseText);
      } catch {
        // fall through to the status-based message
      }
      if (xhr.status >= 200 && xhr.status < 300) resolve(body as Source);
      else {
        const detail = (body as { detail?: unknown } | null)?.detail;
        reject(new Error(typeof detail === "string" ? detail : `Upload failed (${xhr.status})`));
      }
    };
    xhr.onerror = () => {
      polling = false;
      reject(new Error(`Cannot reach the API at ${API_URL}. Is \`make api\` running?`));
    };
    xhr.send(form);
  });
}

export const removeSource = (filename: string) =>
  call<void>(`/api/sources/${encodeURIComponent(filename)}`, { method: "DELETE" });

export const ask = (
  question: string,
  strategy: string,
  generate: boolean,
  sources: string[],
  history: Exchange[] = [],
) =>
  call<QueryResponse>("/api/query", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ question, strategy, generate, sources, history }),
  });
