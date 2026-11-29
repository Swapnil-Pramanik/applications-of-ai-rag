"use client";

import { useRef } from "react";

import type { QueryResponse } from "@/lib/api";
import { gsap, reducedMotion, useGSAP } from "@/lib/motion";

const STATUS: Record<string, string> = {
  found: "found",
  partial: "partly found",
  not_found: "not in document",
  retrieval_only: "retrieval only",
  error: "LLM error",
};

const s = (x: number) => x.toFixed(x < 0.1 ? 2 : 1);

/** The three strategies on the same question, side by side, each with its own answer. */
export default function CompareTable({ rows, chosen }: { rows: QueryResponse[]; chosen: string }) {
  const fastest = Math.min(...rows.filter((r) => r.status !== "error").map((r) => r.strategy_seconds));
  const plan = rows.find((r) => r.plan_seconds > 0)?.plan_seconds ?? 0;
  const slowest = Math.max(...rows.map((r) => r.strategy_seconds), 0.001);
  const root = useRef<HTMLDivElement>(null);

  // Rows slide in, then each speed bar grows to its length: the race, replayed.
  useGSAP(
    () => {
      if (reducedMotion()) return;
      gsap
        .timeline()
        .from("tbody tr", { x: -14, opacity: 0, stagger: 0.09, duration: 0.45 })
        .from("[data-bar]", { scaleX: 0, transformOrigin: "left center", stagger: 0.12, duration: 0.9, ease: "power3.out" }, "-=0.2")
        .from("[data-fastest]", { scale: 0, duration: 0.5, ease: "back.out(3)" }, "-=0.3");
    },
    { scope: root },
  );

  return (
    <div ref={root} className="overflow-x-auto rounded-2xl border border-line bg-card px-3 py-2 shadow-soft">
      <table className="w-full text-left text-xs tabular-nums">
        <thead className="text-faint">
          <tr className="border-b border-line">
            <th className="py-1.5 pr-3 font-medium">Strategy</th>
            <th className="py-1.5 pr-3 text-right font-medium">Retrieve s</th>
            <th className="py-1.5 pr-3 text-right font-medium">Answer s</th>
            <th className="py-1.5 pr-3 text-right font-medium" title="Extra LLM call with the whole document">
              Whole doc s
            </th>
            <th className="py-1.5 pr-3 text-right font-medium" title="Retrieve + answer + whole doc">
              Strategy s
            </th>
            <th className="py-1.5 pr-3 font-medium">Speed</th>
            <th className="py-1.5 font-medium">Result</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr
              key={r.strategy}
              className={`border-b border-line/60 ${r.strategy === chosen ? "font-semibold" : "text-muted"}`}
            >
              <td className="py-1.5 pr-3 whitespace-nowrap">
                {r.strategy_label} <span className="font-normal text-faint">· {r.family_label}</span>
              </td>
              <td className="py-1.5 pr-3 text-right">{s(r.retrieval_seconds)}</td>
              <td className="py-1.5 pr-3 text-right">{r.answer_seconds ? s(r.answer_seconds) : "–"}</td>
              <td className="py-1.5 pr-3 text-right">{r.fallback ? s(r.fallback.seconds) : "–"}</td>
              <td className="py-1.5 pr-3 text-right">
                {s(r.strategy_seconds)}
                {r.strategy_seconds === fastest && (
                  <span data-fastest className="ml-1 inline-block text-faint">
                    ●
                  </span>
                )}
              </td>
              <td className="py-1.5 pr-3">
                <div className="h-1.5 w-24 overflow-hidden rounded-full bg-surface">
                  <div
                    data-bar
                    className={`h-full rounded-full ${r.strategy === chosen ? "bg-ink" : "bg-faint"}`}
                    style={{ width: `${Math.max(4, (r.strategy_seconds / slowest) * 100)}%` }}
                  />
                </div>
              </td>
              <td className="py-1.5 whitespace-nowrap">
                {STATUS[r.status]}
                {r.answered_from === "document" && <span className="text-faint"> (whole doc)</span>}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="mt-1.5 text-[11px] text-faint">
        Each strategy answered the same question, one after another
        {plan > 0 ? ` (after one shared ${s(plan)} s step that understood the question)` : ""}. ● fastest. &quot;Whole doc&quot; means its top
        passages missed and the LLM had to read the whole document. Speed bars are strategy time, longest = slowest.
        Bold: the answer shown above.
      </p>
    </div>
  );
}
