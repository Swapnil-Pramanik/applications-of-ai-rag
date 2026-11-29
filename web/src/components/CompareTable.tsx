"use client";

import { useRef } from "react";

import type { QueryResponse } from "@/lib/api";
import { gsap, reducedMotion, stamp, useGSAP } from "@/lib/motion";

const STATUS: Record<string, string> = {
  found: "found",
  partial: "partly found",
  not_found: "not in document",
  retrieval_only: "retrieval only",
  error: "LLM error",
};

const s = (x: number) => `${x.toFixed(x < 0.1 ? 2 : 1)} s`;

/**
 * The three strategies on the same question. One row per strategy instead of a wide
 * table, so it fits any width without scrolling sideways: the name and total time on
 * top, a speed bar (longest = slowest), then the step times and the result.
 */
export default function CompareTable({ rows, chosen }: { rows: QueryResponse[]; chosen: string }) {
  const fastest = Math.min(...rows.filter((r) => r.status !== "error").map((r) => r.strategy_seconds));
  const plan = rows.find((r) => r.plan_seconds > 0)?.plan_seconds ?? 0;
  const slowest = Math.max(...rows.map((r) => r.strategy_seconds), 0.001);
  const root = useRef<HTMLDivElement>(null);

  // Rows slide in, then each speed bar grows to its length: the race, replayed.
  useGSAP(
    () => {
      if (reducedMotion()) return;
      stamp(root.current);
      gsap
        .timeline({ delay: 0.15 })
        .from("[data-row]", { x: -16, opacity: 0, stagger: 0.09, duration: 0.55, ease: "power3.out" })
        .from("[data-bar]", { scaleX: 0, transformOrigin: "left center", stagger: 0.12, duration: 1, ease: "expo.out" }, "-=0.3")
        .from("[data-fastest]", { scale: 0, duration: 0.5, ease: "back.out(3)" }, "-=0.4");
    },
    { scope: root },
  );

  return (
    <div ref={root} className="overflow-hidden rounded-xl border-2 border-ink bg-card">
      <p className="label border-b-2 border-ink px-4 py-2">Compare · same question, three strategies</p>
      <ul>
        {rows.map((r) => {
          const isChosen = r.strategy === chosen;
          const steps = [
            `retrieve ${s(r.retrieval_seconds)}`,
            `answer ${r.answer_seconds ? s(r.answer_seconds) : "–"}`,
            `whole doc ${r.fallback ? s(r.fallback.seconds) : "–"}`,
          ];
          return (
            <li
              key={r.strategy}
              data-row
              className="group border-b border-ink/15 px-4 py-3 transition-colors duration-300 last:border-0 hover:bg-pop-yellow/30"
            >
              <div className="flex flex-wrap items-baseline justify-between gap-x-3 gap-y-1">
                <span className="min-w-0">
                  <span className={isChosen ? "font-bold" : "font-medium"}>{r.strategy_label}</span>
                  <span className="font-mono text-[11px] text-faint"> · {r.family_label}</span>
                  {isChosen && (
                    <span className="label ml-2 rounded-md border-2 border-ink px-1.5 align-middle text-[10px]">shown above</span>
                  )}
                </span>
                <span className="flex items-center gap-2 font-mono text-[13px] font-bold tabular-nums">
                  {r.strategy_seconds === fastest && (
                    <span data-fastest className="label rounded-md bg-ink px-1.5 py-px text-card">
                      Fastest
                    </span>
                  )}
                  {s(r.strategy_seconds)}
                </span>
              </div>
              <div className="mt-2 h-3 overflow-hidden rounded-full border-2 border-ink bg-card">
                <div
                  data-bar
                  className={`h-full rounded-full transition-colors duration-300 group-hover:bg-pop-blue group-hover:[background-image:none] ${
                    isChosen ? "bg-ink" : "stripes"
                  }`}
                  style={{ width: `${Math.max(4, (r.strategy_seconds / slowest) * 100)}%` }}
                />
              </div>
              <p className="mt-1.5 font-mono text-[11px] text-muted tabular-nums">
                {steps.join(" · ")} · <span className="font-bold text-ink">{STATUS[r.status]}</span>
                {r.answered_from === "document" && " (read the whole document)"}
              </p>
            </li>
          );
        })}
      </ul>
      <p className="border-t-2 border-ink px-4 py-2 text-[11px] leading-relaxed text-faint">
        Each strategy answered the same question, one after another
        {plan > 0 ? ` (after one shared ${s(plan)} step that understood the question)` : ""}. Time = retrieve + answer +
        whole doc; the bar is that time, longest = slowest. &quot;Whole doc&quot; means its top passages missed and the
        LLM had to read the whole document.
      </p>
    </div>
  );
}
