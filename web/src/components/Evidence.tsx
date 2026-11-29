"use client";

import { useState } from "react";

import type { QueryResponse } from "@/lib/api";

/** The passages the strategy retrieved, best first. */
export default function Evidence({ result }: { result: QueryResponse }) {
  const [open, setOpen] = useState<number | null>(null);
  const { passages } = result;
  if (passages.length === 0) return <p className="text-sm text-muted">No passages were retrieved.</p>;
  const scoreNote =
    result.family === "uninformed"
      ? "BM25 score (shared-word weight)"
      : result.family === "informed"
        ? "cosine similarity of meanings"
        : "cross-encoder relevance score";

  return (
    <div>
      <p className="pb-2 font-mono text-[11px] text-faint">
        Top passages from {result.strategy_label} · score = {scoreNote}
        {result.answered_from === "document" && ". They did not answer, so the whole document was read."}
      </p>
      <div className="overflow-hidden rounded-xl border-2 border-ink bg-card">
      {passages.map((p) => (
        <div key={p.rank} data-passage className="border-t border-ink/20 first:border-t-0">
          <button
            type="button"
            onClick={() => setOpen(open === p.rank ? null : p.rank)}
            className={`group grid w-full grid-cols-[1.5rem_1fr_auto] items-center gap-x-3 px-3 py-2 text-left text-sm transition-colors ${
              open === p.rank ? "bg-pop-orange" : "hover:bg-pop-yellow/35"
            }`}
            aria-expanded={open === p.rank}
          >
            <span className="font-mono text-xs font-bold tabular-nums">{String(p.rank).padStart(2, "0")}</span>
            <span className="min-w-0 truncate">
              {p.title} <span className="font-mono text-xs opacity-70">· p. {p.page_number}</span>
            </span>
            <span className="font-mono text-xs tabular-nums">{p.score.toFixed(2)}</span>
          </button>
          {open === p.rank && (
            <p className="fade-up mx-3 my-2.5 rounded-sm border-l-4 border-pop-orange pl-3 text-sm leading-relaxed whitespace-pre-line text-muted">
              {p.text}
            </p>
          )}
        </div>
      ))}
      </div>
    </div>
  );
}
