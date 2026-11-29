import CountUp from "@/components/CountUp";
import type { QueryResponse } from "@/lib/api";

const s = (x: number) => `${x.toFixed(x < 0.1 ? 2 : 1)} s`;

/** One quiet line: what ran for this answer and how long each step took. */
export default function Steps({ result }: { result: QueryResponse }) {
  const fb = result.fallback;
  const parts: { name: string; time?: number; title: string; strong?: boolean }[] = [];
  if (result.plan_seconds > 0) {
    parts.push({
      name: result.plan_cached ? "Understand question (reused)" : "Understand question",
      time: result.plan_seconds,
      title: "One small LLM call rewrites the question and plans the searches (same for every strategy)",
    });
  }
  parts.push({
    name: `Retrieve ${result.passages.length} passages`,
    time: result.retrieval_seconds,
    title: `${result.strategy_label}, ${result.search_queries.length} search(es)`,
  });
  if (result.status !== "retrieval_only" && !(result.status === "error" && result.answer_seconds === 0)) {
    parts.push({ name: "Answer from passages", time: result.answer_seconds, title: "LLM call with the top passages" });
  }
  if (fb) {
    parts.push({
      name: fb.truncated
        ? `Read full pages (${fb.passages_read} of ${fb.total_passages} passages)`
        : `Read whole document (${fb.passages_read} passages)`,
      time: fb.seconds,
      title: fb.truncated
        ? "The top passages did not answer, so the LLM was asked again with the full pages they came from, plus the next-best passages"
        : "The top passages did not answer, so the LLM was asked again with the whole document",
      strong: true,
    });
  }
  return (
    <p className="font-mono text-[11.5px] leading-6 text-muted">
      <span className="rounded-md bg-ink px-1.5 py-0.5 font-bold text-card uppercase">{result.strategy_label}</span>
      <span className="text-faint"> · {result.family_label}</span>
      {parts.map((p) => (
        <span key={p.name} title={p.title} className={p.strong ? "text-ink" : undefined}>
          {" "}
          · {p.name} {p.time !== undefined && <span className="tabular-nums">{s(p.time)}</span>}
        </span>
      ))}
      <span className="font-bold text-ink">
        {" "}
        · total <CountUp value={s(result.seconds)} className="rounded-md border-2 border-ink px-1" />
      </span>
      {result.waited_seconds > 0 && (
        <span className="text-faint" title="Groq's free tier allows about 8,000 tokens a minute">
          {" "}
          (plus {Math.round(result.waited_seconds)} s waiting for the LLM rate limit, not counted)
        </span>
      )}
    </p>
  );
}
