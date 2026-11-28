"use client";

import { useState } from "react";

import type { QueryResponse } from "@/lib/api";

/** The passages the search returned, and the order it expanded nodes in. */
export default function Evidence({ result }: { result: QueryResponse }) {
  const [open, setOpen] = useState<number | null>(null);
  const { passages, search, family } = result;
  const scoreName = family === "uninformed" ? "share of the question's keywords" : "heuristic promise (higher is better)";

  return (
    <div className="space-y-4">
      <div>
        <p className="pb-1 text-xs text-faint">Search order (first {search.trace.length} nodes expanded)</p>
        <ol className="flex flex-wrap gap-x-1.5 gap-y-1 text-xs text-muted">
          {search.trace.map((label, i) => (
            <li key={i} className="flex items-center gap-1.5">
              {i > 0 && <span className="text-faint">→</span>}
              <span className="rounded-md bg-surface px-1.5 py-0.5">{label}</span>
            </li>
          ))}
          {search.nodes_expanded > search.trace.length && <li className="text-faint">→ …</li>}
        </ol>
      </div>

      <div className="space-y-1">
        <p className="pb-1 text-xs text-faint">Passages handed to the LLM · score = {scoreName}</p>
        {passages.length === 0 && <p className="text-sm text-muted">The search returned no passages.</p>}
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
              <span className="relative col-start-2 col-end-4 mt-1.5 h-0.5 rounded-full bg-line">
                <span
                  className="absolute inset-y-0 left-0 rounded-full bg-ink"
                  style={{ width: `${Math.max(0, Math.min(1, p.score)) * 100}%` }}
                />
              </span>
            </button>
            {open === p.rank && (
              <p className="fade-up mx-2 mb-2 border-l border-line pl-3 text-sm leading-relaxed text-muted">{p.text}</p>
            )}
          </div>
        ))}
      </div>
    </div>
  );
}
