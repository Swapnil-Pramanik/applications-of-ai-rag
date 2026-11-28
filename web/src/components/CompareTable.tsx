import type { QueryResponse } from "@/lib/api";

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
  return (
    <div className="overflow-x-auto">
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
                {r.strategy_seconds === fastest && <span className="ml-1 text-faint">●</span>}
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
        passages missed and the LLM had to read the whole document. Bold: the answer shown above.
      </p>
    </div>
  );
}
