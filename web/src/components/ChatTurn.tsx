"use client";

import { ChevronRight, SearchX, TriangleAlert } from "lucide-react";
import { useCallback, useEffect, useState } from "react";

import CitationBubble from "@/components/CitationBubble";
import CompareTable from "@/components/CompareTable";
import Evidence from "@/components/Evidence";
import Steps from "@/components/Steps";
import type { QueryResponse } from "@/lib/api";
import { useTypewriter } from "@/lib/useTypewriter";

export interface Turn {
  id: number;
  question: string;
  strategy: string;
  strategyLabel: string;
  generate: boolean;
  compare: boolean;
  sourceCount: number;
  result?: QueryResponse;
  // Compare mode: every strategy, each with its own answer.
  comparison?: QueryResponse[];
  error?: string;
}

interface Segment {
  text: string;
  sources: number[];
  heading?: string; // shown above this segment
  muted?: boolean;
}

interface Reply {
  kind: "answer" | "not_found" | "error" | "info";
  lead?: string;
  segments: Segment[];
}

/** What the assistant says, as plain text segments, so it can be typed out. */
function replyFor(turn: Turn): Reply | null {
  if (turn.error) return { kind: "error", lead: "Something went wrong.", segments: [{ text: turn.error, sources: [] }] };
  const r = turn.result;
  if (!r) return null;
  const claims: Segment[] = r.claims.map((c) => ({ text: c.text, sources: c.sources }));
  if (r.status === "found") return { kind: "answer", segments: claims };
  if (r.status === "partial") {
    return {
      kind: "answer",
      segments: [...claims, { text: r.missing ?? "", sources: [], heading: "Not covered by the document", muted: true }],
    };
  }
  if (r.status === "not_found") {
    const read =
      r.fallback && !r.fallback.error
        ? r.fallback.truncated
          ? " in the parts it read (the full pages around the best passages)"
          : " even after reading the whole document"
        : "";
    return {
      kind: "not_found",
      lead: `Couldn't find this in your document${read}.`,
      segments: [{ text: r.missing ?? "", sources: [], muted: true }],
    };
  }
  if (r.status === "error") {
    return { kind: "error", lead: "The LLM is unavailable right now.", segments: [{ text: r.error ?? "", sources: [] }] };
  }
  return {
    kind: "info",
    segments: [{ text: "Answer writing is switched off, so here is only what retrieval found. Open the passages below.", sources: [] }],
  };
}

/** How the question was understood and which searches ran, when that differs from what was typed. */
function Understood({ result, typed }: { result: QueryResponse; typed: string }) {
  const rewritten = result.standalone_question && result.standalone_question.trim() !== typed.trim();
  const several = result.search_queries.length > 1;
  if (!rewritten && !several) return null;
  return (
    <p className="text-xs text-muted">
      {rewritten && (
        <>
          Understood as <span className="text-ink">&ldquo;{result.standalone_question}&rdquo;</span>
          {several ? ". " : ""}
        </>
      )}
      {several && (
        <>
          Searched for{" "}
          {result.search_queries.map((q, i) => (
            <span key={q}>
              {i > 0 && " · "}
              <span className="rounded-md bg-surface px-1.5 py-0.5">{q}</span>
            </span>
          ))}
        </>
      )}
    </p>
  );
}

function Avatar() {
  return (
    <div className="grid h-7 w-7 shrink-0 place-items-center rounded-full bg-ink text-[13px] font-semibold text-bg" aria-hidden>
      G
    </div>
  );
}

function Thinking({ turn }: { turn: Turn }) {
  return (
    <p className="shimmer pt-0.5 text-[15px]">
      {turn.compare ? "Trying all three strategies" : `Searching with ${turn.strategyLabel.toLowerCase()}`} over{" "}
      {turn.sourceCount} source{turn.sourceCount === 1 ? "" : "s"}
      {turn.generate ? " and writing an answer…" : "…"}
    </p>
  );
}

export default function ChatTurn({ turn, animate, onGrow }: { turn: Turn; animate: boolean; onGrow: () => void }) {
  const [showEvidence, setShowEvidence] = useState(false);
  // The open citation: its number, and the button it was opened from (the bubble anchors there).
  const [cited, setCited] = useState<{ n: number; key: string; anchor: HTMLElement } | null>(null);
  const closeCitation = useCallback(() => setCited(null), []);
  const reply = replyFor(turn);
  const total = reply ? reply.segments.reduce((n, s) => n + s.text.length, 0) : 0;
  const { shown, done } = useTypewriter(total, animate && reply !== null);
  const running = !turn.result && !turn.error;
  const citation = cited ? turn.result?.sources.find((s) => s.number === cited.n) : undefined;

  // Keep the newest text in view while it types.
  useEffect(() => {
    onGrow();
  }, [shown, done, onGrow]);

  // Where each segment starts in the typed stream, so each shows its own slice.
  const starts = (reply?.segments ?? []).map((_, i, all) => all.slice(0, i).reduce((n, seg) => n + seg.text.length, 0));
  const Icon = reply?.kind === "error" ? TriangleAlert : SearchX;

  return (
    <div className="space-y-6">
      <div className="flex flex-col items-end">
        <div className="inverse max-w-[85%] rounded-3xl bg-surface px-4 py-2.5 leading-relaxed whitespace-pre-wrap">{turn.question}</div>
      </div>

      <div className="flex gap-4">
        <Avatar />
        <div className="min-w-0 flex-1">
          {running && <Thinking turn={turn} />}

          {reply && (
            <div className="text-[15.5px] leading-7">
              {(reply.kind === "not_found" || reply.kind === "error") && (
                <p className="mb-1 flex items-center gap-2 font-semibold">
                  <Icon size={15} />
                  {reply.lead}
                </p>
              )}
              <div className={reply.kind === "info" || reply.kind === "error" ? "text-muted" : "space-y-3"}>
                {reply.segments.map((seg, i) => {
                  const visible = Math.min(seg.text.length, Math.max(0, shown - starts[i]));
                  if (visible === 0 && i > 0) return null;
                  const complete = visible === seg.text.length;
                  const typing = !done && !complete;
                  return (
                    <div key={i}>
                      {seg.heading && (
                        <p className="mt-4 mb-0.5 text-[11px] font-medium tracking-wider text-faint uppercase">{seg.heading}</p>
                      )}
                      <p className={`${typing ? "caret" : ""} ${seg.muted ? "text-muted" : ""}`}>
                        {seg.text.slice(0, visible)}
                        {complete &&
                          seg.sources.map((n) => {
                            const key = `${i}-${n}`;
                            const open = cited?.key === key;
                            return (
                              <sup key={n}>
                                <button
                                  type="button"
                                  onClick={(e) => setCited(open ? null : { n, key, anchor: e.currentTarget })}
                                  className={`fade-up ml-0.5 inline-block min-w-4 rounded-full px-1 text-[10px] leading-4 font-semibold transition-colors ${
                                    open ? "bg-ink text-bg" : "bg-surface text-ink hover:bg-line"
                                  }`}
                                  aria-label={`Citation ${n}`}
                                  aria-expanded={open}
                                >
                                  {n}
                                </button>
                              </sup>
                            );
                          })}
                      </p>
                    </div>
                  );
                })}
              </div>
            </div>
          )}

          {turn.result && done && turn.result.calculations.length > 0 && (
            <div className="fade-up mt-4 rounded-2xl bg-surface px-4 py-3">
              <p className="text-[11px] font-medium tracking-wider text-faint uppercase">Calculator</p>
              <ul className="mt-1.5 space-y-1 font-mono text-[12.5px] leading-relaxed">
                {turn.result.calculations.map((c) => (
                  <li key={c.name} className="break-words">
                    <span className="text-muted">{c.name.replace(/_/g, " ")}</span> = {c.expression}{" "}
                    = <span className="font-semibold text-ink">{c.value}</span>
                  </li>
                ))}
              </ul>
              <p className="mt-1.5 text-[11px] text-faint">
                The model wrote these expressions from your document; the app computed them exactly.
              </p>
            </div>
          )}

          {citation && cited && (
            <CitationBubble citation={citation} anchor={cited.anchor} onClose={closeCitation} />
          )}

          {turn.result && done && (
            <div className="fade-up mt-4 space-y-2">
              {turn.result.answered_from === "document" && (
                <p className="text-xs text-muted">
                  The top passages from {turn.result.strategy_label} did not answer this, so the answer was found by
                  reading {turn.result.fallback?.truncated ? "the full pages around them" : "the whole document"}.
                </p>
              )}
              {turn.result.fallback?.error && <p className="text-xs text-muted">{turn.result.fallback.error}</p>}
              <Understood result={turn.result} typed={turn.question} />
              <Steps result={turn.result} />
              {turn.comparison && (
                <div className="pt-2">
                  <CompareTable rows={turn.comparison} chosen={turn.strategy} />
                </div>
              )}
              <button
                type="button"
                onClick={() => setShowEvidence(!showEvidence)}
                className="flex items-center gap-1 text-xs text-muted hover:text-ink"
                aria-expanded={showEvidence}
              >
                <ChevronRight size={14} className={`transition-transform ${showEvidence ? "rotate-90" : ""}`} />
                Retrieved passages
              </button>
              {showEvidence && (
                <div className="fade-up pt-1">
                  <Evidence result={turn.result} />
                </div>
              )}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
