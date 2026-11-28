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
    <div className="space-y-1">
      <p className="pb-1 text-xs text-faint">
        Top passages from {result.strategy_label} · score = {scoreNote}
        {result.answered_from === "document" && ". They did not answer, so the whole document was read."}
      </p>
      {passages.map((p) => (
        <div key={p.rank}>
          <button
            type="button"
            onClick={() => setOpen(open === p.rank ? null : p.rank)}
            className="group grid w-full grid-cols-[1.25rem_1fr_auto] items-center gap-x-3 rounded-lg px-2 py-1.5 text-left text-sm hover:bg-surface"
            aria-expanded={open === p.rank}
          >
            <span className="text-xs text-faint tabular-nums">{p.rank}</span>
            <span className="min-w-0 truncate text-muted group-hover:text-ink">
              {p.title} <span className="text-faint">· p. {p.page_number}</span>
            </span>
            <span className="text-xs tabular-nums">{p.score.toFixed(2)}</span>
          </button>
          {open === p.rank && (
            <p className="fade-up mx-2 mb-2 border-l border-line pl-3 text-sm leading-relaxed whitespace-pre-line text-muted">
              {p.text}
            </p>
          )}
        </div>
      ))}
    </div>
  );
}
