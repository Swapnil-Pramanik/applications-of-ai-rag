import type { QueryResponse } from "@/lib/api";

const n = (x: number) => x.toLocaleString("en-US");

/** Every algorithm on the same question, search only (no LLM calls), side by side. */
export default function CompareTable({ rows, chosen }: { rows: QueryResponse[]; chosen: string }) {
  const fewest = Math.min(...rows.map((r) => r.search.nodes_expanded));
  return (
    <div className="overflow-x-auto">
      <table className="w-full text-left text-xs tabular-nums">
        <thead className="text-faint">
          <tr className="border-b border-line">
            <th className="py-1.5 pr-3 font-medium">Algorithm</th>
            <th className="py-1.5 pr-3 font-medium">Family</th>
            <th className="py-1.5 pr-3 text-right font-medium" title="Nodes taken off the frontier (time cost)">
              Expanded
            </th>
            <th className="py-1.5 pr-3 text-right font-medium" title="Largest frontier (memory cost)">
              Frontier
            </th>
            <th className="py-1.5 pr-3 text-right font-medium">ms</th>
            <th className="py-1.5 font-medium">Top passage</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => {
            const top = r.passages[0];
            return (
              <tr key={r.algorithm} className={`border-b border-line/60 ${r.algorithm === chosen ? "font-semibold" : "text-muted"}`}>
                <td className="py-1.5 pr-3 whitespace-nowrap">{r.algorithm_label}</td>
                <td className="py-1.5 pr-3">{r.family}</td>
                <td className="py-1.5 pr-3 text-right">
                  {n(r.search.nodes_expanded)}
                  {r.search.nodes_expanded === fewest && <span className="ml-1 text-faint">●</span>}
                </td>
                <td className="py-1.5 pr-3 text-right">{n(r.search.max_frontier)}</td>
                <td className="py-1.5 pr-3 text-right">{r.search.ms.toFixed(1)}</td>
                <td className="max-w-48 truncate py-1.5" title={top?.text}>
                  {top ? `${top.title} · p. ${top.page_number}` : "none"}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
      <p className="mt-1.5 text-[11px] text-faint">
        Search only, no LLM calls. ● fewest nodes expanded. Bold: the algorithm that wrote the answer above. Accuracy over
        60 checked questions is in the Guide panel.
      </p>
    </div>
  );
}
