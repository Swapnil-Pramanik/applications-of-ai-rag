"use client";

import { FileText } from "lucide-react";
import { useRef } from "react";

import CountUp from "@/components/CountUp";

import type { UploadProgress as ServerProgress } from "@/lib/api";
import { gsap, reducedMotion, stamp, useGSAP } from "@/lib/motion";

export interface Upload {
  filename: string;
  size: number;
  bytes: number; // 0..1 of the file sent
  server: ServerProgress | null;
}

/**
 * Overall progress (0..1) and a label. Sending the bytes is the first 10%; reading
 * pages (or OCR) is the next 30%; reading charts and diagrams (vision model) the next
 * 15%; indexing passages is the last 45%. Model loading (first upload only) holds the
 * bar where it is.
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
        fraction: 0.1 + 0.3 * part(s.done, s.total),
        label: s.total > 1 ? `Reading page ${s.done} of ${s.total}` : "Reading the file…",
        busy: false,
      };
    case "ocr":
      return {
        fraction: 0.1 + 0.3 * part(s.done, s.total),
        label: `Reading scanned page ${Math.min(s.done + 1, s.total)} of ${s.total} (OCR)`,
        busy: false,
      };
    case "figures":
      return {
        fraction: 0.4 + 0.15 * part(s.done, s.total),
        label: `Reading chart ${Math.min(s.done + 1, s.total)} of ${s.total} (vision model)`,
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
  const root = useRef<HTMLDivElement>(null);
  const bar = useRef<HTMLDivElement>(null);

  // The card slides in, and a highlight sweeps along the bar while it fills.
  useGSAP(
    () => {
      if (reducedMotion()) return;
      stamp(root.current);
      // The stripes march along the bar while it fills.
      gsap.to(bar.current, { backgroundPosition: "34px 0px", duration: 0.8, ease: "none", repeat: -1 });
    },
    { scope: root },
  );
  // The bar eases to each new value instead of jumping.
  useGSAP(
    () => {
      const width = `${Math.max(2, percent)}%`;
      if (reducedMotion()) gsap.set(bar.current, { width });
      else gsap.to(bar.current, { width, duration: 0.8, ease: "expo.out" });
    },
    { dependencies: [percent] },
  );

  return (
    <div ref={root} className="rounded-xl border-2 border-ink bg-card px-3 py-2.5 text-left" aria-live="polite">
      <div className="flex items-center gap-2">
        <FileText size={15} className="shrink-0" />
        <span className="min-w-0 flex-1 truncate text-sm font-bold" title={upload.filename}>
          {upload.filename}
        </span>
        <span className="shrink-0 font-mono text-[11px] text-faint tabular-nums">{size(upload.size)}</span>
      </div>
      <div
        className="mt-2.5 h-4 overflow-hidden rounded-full border-2 border-ink bg-card"
        role="progressbar"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={percent}
        aria-label={`Adding ${upload.filename}`}
      >
        <div ref={bar} className={`stripes-pop h-full w-[2%] border-r-2 border-ink ${busy ? "animate-pulse" : ""}`} />
      </div>
      <div className="mt-2 flex justify-between font-mono text-[11px] text-muted">
        <span className="truncate">{label}</span>
        <CountUp value={`${percent}%`} duration={0.7} className="shrink-0 pl-2 font-bold text-ink" />
      </div>
    </div>
  );
}
