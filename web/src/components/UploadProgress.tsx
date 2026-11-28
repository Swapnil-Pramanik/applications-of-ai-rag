import { FileText } from "lucide-react";

import type { UploadProgress as ServerProgress } from "@/lib/api";

export interface Upload {
  filename: string;
  size: number;
  bytes: number; // 0..1 of the file sent
  server: ServerProgress | null;
}

/**
 * Overall progress (0..1) and a label. Sending the bytes is the first 10%; reading
 * pages (or OCR) is the next 45%; indexing passages is the last 45%. Model loading
 * (first upload only) holds the bar where it is.
 */
export function describe(upload: Upload): { fraction: number; label: string; busy: boolean } {
  const s = upload.server;
  const part = (done: number, total: number) => (total > 0 ? Math.min(1, done / total) : 0);
  if (!s || upload.bytes < 1) {
    return { fraction: 0.1 * upload.bytes, label: `Uploading ${Math.round(upload.bytes * 100)}%`, busy: false };
  }
  switch (s.stage) {
    case "receiving":
      return { fraction: 0.1, label: "Opening the file…", busy: true };
    case "reading":
      return {
        fraction: 0.1 + 0.45 * part(s.done, s.total),
        label: s.total > 1 ? `Reading page ${s.done} of ${s.total}` : "Reading the file…",
        busy: false,
      };
    case "ocr":
      return {
        fraction: 0.1 + 0.45 * part(s.done, s.total),
        label: `Reading scanned page ${Math.min(s.done + 1, s.total)} of ${s.total} (OCR)`,
        busy: false,
      };
    case "loading_models":
      return { fraction: s.done ? 0.97 : 0.55, label: "Loading the AI models (first upload only)…", busy: true };
    case "indexing":
      return {
        fraction: 0.55 + 0.42 * part(s.done, s.total),
        label: `Indexing passages ${s.done} of ${s.total}`,
        busy: false,
      };
    default:
      return { fraction: 0.97, label: "Finishing…", busy: true };
  }
}

function size(bytes: number) {
  return bytes < 1024 * 1024 ? `${Math.max(1, Math.round(bytes / 1024))} KB` : `${(bytes / 1024 / 1024).toFixed(1)} MB`;
}

/** A file being added: name, size, what the server is doing, and a progress bar. */
export default function UploadProgress({ upload }: { upload: Upload }) {
  const { fraction, label, busy } = describe(upload);
  const percent = Math.round(fraction * 100);
  return (
    <div className="fade-up rounded-xl border border-line px-3 py-2.5 text-left" aria-live="polite">
      <div className="flex items-center gap-2">
        <FileText size={15} className="shrink-0 text-faint" />
        <span className="min-w-0 flex-1 truncate text-sm" title={upload.filename}>
          {upload.filename}
        </span>
        <span className="shrink-0 text-xs text-faint tabular-nums">{size(upload.size)}</span>
      </div>
      <div
        className="mt-2 h-1 overflow-hidden rounded-full bg-line"
        role="progressbar"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={percent}
        aria-label={`Adding ${upload.filename}`}
      >
        <div
          className={`h-full rounded-full bg-ink transition-[width] duration-300 ease-out ${busy ? "animate-pulse" : ""}`}
          style={{ width: `${Math.max(2, percent)}%` }}
        />
      </div>
      <div className="mt-1.5 flex justify-between text-xs text-muted">
        <span className="truncate">{label}</span>
        <span className="shrink-0 pl-2 tabular-nums">{percent}%</span>
      </div>
    </div>
  );
}
