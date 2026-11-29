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
      stamp(root.current, 4);
      gsap
        .timeline({ delay: 0.15 })
        .from("tbody tr", { x: -20, opacity: 0, stagger: 0.09, duration: 0.55 })
        .from("[data-bar]", { scaleX: 0, transformOrigin: "left center", stagger: 0.12, duration: 1, ease: "expo.out" }, "-=0.3")
        .from("[data-fastest]", { scale: 0, rotate: -90, duration: 0.5, ease: "back.out(3)" }, "-=0.4");
    },
    { scope: root },
  );

  return (
    <div ref={root} className="brut overflow-x-auto border-2 border-ink bg-card">
      <p className="label border-b-2 border-ink px-3 py-1.5">Compare · same question, three strategies</p>
      <table className="mx-3 my-1 w-[calc(100%-1.5rem)] text-left font-mono text-[11.5px] tabular-nums">
        <thead className="label text-faint">
          <tr className="border-b-2 border-ink">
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
              className={`border-b border-ink/20 last:border-0 ${r.strategy === chosen ? "font-bold" : "text-muted"}`}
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
                  <span data-fastest className="ml-1.5 inline-block h-2 w-2 bg-ink align-middle" aria-label="fastest" />
                )}
              </td>
              <td className="py-1.5 pr-3">
                <div className="h-3 w-24 border-2 border-ink bg-card">
                  <div
                    data-bar
                    className={`h-full ${r.strategy === chosen ? "bg-ink" : "stripes"}`}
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
      <p className="border-t-2 border-ink px-3 py-2 text-[11px] text-faint">
        Each strategy answered the same question, one after another
        {plan > 0 ? ` (after one shared ${s(plan)} s step that understood the question)` : ""}. ■ fastest. &quot;Whole doc&quot; means its top
        passages missed and the LLM had to read the whole document. Speed bars are strategy time, longest = slowest.
        Bold: the answer shown above.
      </p>
    </div>
  );
}
