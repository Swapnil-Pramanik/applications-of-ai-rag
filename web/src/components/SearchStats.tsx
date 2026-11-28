import type { QueryResponse } from "@/lib/api";

const n = (x: number) => x.toLocaleString("en-US");

/** One quiet line with the textbook costs of the search that just ran. */
export default function SearchStats({ result }: { result: QueryResponse }) {
  const { search } = result;
  const goals =
    search.goals_found === null
      ? null
      : search.goals_found === 0
        ? "no passage passed the keyword goal test"
        : `${search.goals_found} passage${search.goals_found === 1 ? "" : "s"} passed the goal test`;
  return (
    <p className="text-xs text-muted">
      <span className="font-medium text-ink">{result.algorithm_label}</span>
      <span className="text-faint"> · {result.family}</span>
      <span title="Nodes taken off the frontier and examined (time cost)">
        {" "}
        · expanded {n(search.nodes_expanded)} of {n(search.total_nodes)} nodes
      </span>
      <span title="Largest the frontier grew (memory cost)"> · frontier {n(search.max_frontier)}</span>
      <span title="Search time, including embedding the question for algorithms with a heuristic">
        {" "}
        · {search.ms.toFixed(1)} ms
      </span>
      {goals && <span className="text-faint"> · {goals}</span>}
    </p>
  );
}
