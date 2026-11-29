"use client";

import { FileText } from "lucide-react";
import { useRef } from "react";

import CountUp from "@/components/CountUp";

import type { UploadProgress as ServerProgress } from "@/lib/api";
import { gsap, reducedMotion, useGSAP } from "@/lib/motion";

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
  const root = useRef<HTMLDivElement>(null);
  const bar = useRef<HTMLDivElement>(null);

  // The card slides in, and a highlight sweeps along the bar while it fills.
  useGSAP(
    () => {
      if (reducedMotion()) return;
      gsap.from(root.current, { y: 10, opacity: 0, scale: 0.97, duration: 0.5, ease: "back.out(1.7)" });
      gsap.fromTo("[data-sheen]", { xPercent: -100 }, { xPercent: 400, duration: 1.4, ease: "power1.inOut", repeat: -1, repeatDelay: 0.3 });
    },
    { scope: root },
  );
  // The bar eases to each new value instead of jumping.
  useGSAP(
    () => {
      const width = `${Math.max(2, percent)}%`;
      if (reducedMotion()) gsap.set(bar.current, { width });
      else gsap.to(bar.current, { width, duration: 0.7, ease: "power2.out" });
    },
    { dependencies: [percent] },
  );

  return (
    <div ref={root} className="rounded-xl border border-line bg-card px-3 py-2.5 text-left shadow-soft" aria-live="polite">
      <div className="flex items-center gap-2">
        <FileText size={15} className="shrink-0 text-faint" />
        <span className="min-w-0 flex-1 truncate text-sm" title={upload.filename}>
          {upload.filename}
        </span>
        <span className="shrink-0 text-xs text-faint tabular-nums">{size(upload.size)}</span>
      </div>
      <div
        className="mt-2 h-1.5 overflow-hidden rounded-full bg-surface"
        role="progressbar"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={percent}
        aria-label={`Adding ${upload.filename}`}
      >
        <div
          ref={bar}
          className={`relative h-full w-[2%] overflow-hidden rounded-full bg-ink ${busy ? "animate-pulse" : ""}`}
        >
          <span data-sheen className="absolute inset-y-0 left-0 w-1/4 bg-gradient-to-r from-transparent via-white/50 to-transparent" />
        </div>
      </div>
      <div className="mt-1.5 flex justify-between text-xs text-muted">
        <span className="truncate">{label}</span>
        <CountUp value={`${percent}%`} duration={0.7} className="shrink-0 pl-2" />
      </div>
    </div>
  );
}
