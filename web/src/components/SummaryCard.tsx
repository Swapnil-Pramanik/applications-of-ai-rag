"use client";

import { ChevronDown } from "lucide-react";
import { useState } from "react";

import type { Source } from "@/lib/api";

/**
 * Floating, rounded card in the top-right corner with the summary of each selected
 * source. Open by default on wide screens, folded to a small pill elsewhere so it
 * never covers the chat; the reader can fold or unfold it either way.
 */
export default function SummaryCard({ sources }: { sources: Source[] }) {
  // null = not toggled yet: CSS decides (open from 1280px up), so server and client agree.
  const [open, setOpen] = useState<boolean | null>(null);
  if (sources.length === 0) return null;
  const toggle = () => setOpen(open === null ? !window.matchMedia("(min-width: 1280px)").matches : !open);
  const body = open === null ? "hidden xl:block" : open ? "block" : "hidden";
  const chevron = open === null ? "xl:rotate-180" : open ? "rotate-180" : "";

  return (
    <div className="inverse fade-up absolute top-16 right-4 z-20 w-[min(20rem,calc(100%-2rem))] rounded-2xl border border-line bg-bg/95 shadow-[0_8px_30px_rgba(0,0,0,0.18)] backdrop-blur">
      <button
        type="button"
        onClick={toggle}
        className="flex w-full items-center justify-between gap-2 px-4 py-2.5 text-left"
        aria-expanded={open ?? undefined}
      >
        <span className="text-[11px] font-medium tracking-wider text-faint uppercase">
          Summary{sources.length > 1 ? ` · ${sources.length} sources` : ""}
        </span>
        <ChevronDown size={15} className={`text-faint transition-transform ${chevron}`} />
      </button>
      <div className={`max-h-[50vh] space-y-4 overflow-y-auto px-4 pb-4 ${body}`}>
        {sources.map((s) => (
          <div key={s.filename}>
            {sources.length > 1 && <div className="truncate text-xs text-faint">{s.filename}</div>}
            <p className="mt-0.5 text-sm leading-relaxed">
              {s.summary ??
                (s.guide_status === "pending" ? (
                  <span className="shimmer">Reading the document…</span>
                ) : (
                  <span className="text-muted">No summary (the LLM was unavailable).</span>
                ))}
            </p>
          </div>
        ))}
      </div>
    </div>
  );
}
