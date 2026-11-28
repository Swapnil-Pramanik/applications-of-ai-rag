"use client";

import type { Meta, Source, Strategy } from "@/lib/api";

interface Props {
  meta: Meta | null;
  guides: Source[];
  strategy: string;
  generate: boolean;
  compare: boolean;
  onStrategy: (key: string) => void;
  onGenerate: (on: boolean) => void;
  onCompare: (on: boolean) => void;
}

const FALLBACK: Strategy[] = [
  {
    key: "hybrid+rerank",
    label: "Hybrid + reranker",
    family: "reranked",
    family_label: "Informed + reranked",
    blurb: "",
  },
];

function Heading({ children }: { children: React.ReactNode }) {
  return <h3 className="text-[11px] font-medium tracking-wider text-faint uppercase">{children}</h3>;
}

function Switch({ on, label, onChange }: { on: boolean; label: string; onChange: (on: boolean) => void }) {
  return (
    <button
      type="button"
      role="switch"
      aria-checked={on}
      aria-label={label}
      onClick={() => onChange(!on)}
      className={`relative h-5 w-9 shrink-0 rounded-full transition-colors ${on ? "bg-accent" : "bg-line"}`}
    >
      <span
        className={`absolute top-0.5 left-0.5 h-4 w-4 rounded-full bg-bg shadow-sm transition-transform ${on ? "translate-x-4" : ""}`}
      />
    </button>
  );
}

export default function GuidePanel(props: Props) {
  const { meta, guides, strategy, generate, compare } = props;
  const strategies = meta?.strategies ?? FALLBACK;
  const label = (key: string) => strategies.find((s) => s.key === key)?.label ?? key;
  const budget = meta ? Math.round(meta.fallback_max_chars / 1000) : 14;

  return (
    <div className="space-y-8">
      <section className="space-y-3">
        <Heading>Retrieval strategy</Heading>
        <div className="space-y-2.5">
          {strategies.map((s) => (
            <label key={s.key} className="flex cursor-pointer gap-2.5 text-sm">
              <input
                type="radio"
                name="strategy"
                value={s.key}
                checked={strategy === s.key}
                onChange={() => props.onStrategy(s.key)}
                className="mt-1 accent-[var(--ink)]"
              />
              <span>
                <span className="block text-[11px] font-medium tracking-wider text-faint uppercase">
                  {s.family_label}
                </span>
                <span className={strategy === s.key ? "text-ink" : "text-muted"}>{s.label}</span>
                {s.blurb && <span className="block text-xs text-faint">{s.blurb}</span>}
              </span>
            </label>
          ))}
        </div>
        <div className="flex items-center justify-between gap-3 pt-2 text-sm">
          <span className="text-muted">
            Compare all three
            <span className="block text-xs text-faint">Answers with each strategy in turn (3+ LLM calls)</span>
          </span>
          <Switch on={compare} label="Compare all three strategies" onChange={props.onCompare} />
        </div>
        <div className="flex items-center justify-between gap-3 text-sm">
          <span className="text-muted">
            Write answers
            <span className="block text-xs text-faint">Off: retrieval only, no API use</span>
          </span>
          <Switch on={generate} label="Write answers with the LLM" onChange={props.onGenerate} />
        </div>
        <div className="flex items-center justify-between text-sm">
          <span className="text-muted">Model</span>
          <span>{meta?.llm ?? "…"}</span>
        </div>
      </section>

      <section>
        <Heading>Summary</Heading>
        {guides.length === 0 ? (
          <p className="mt-2 text-sm text-muted">Select a source to see its summary.</p>
        ) : (
          <div className="mt-2 space-y-4">
            {guides.map((g) => (
              <div key={g.filename}>
                <div className="truncate text-xs text-faint">{g.filename}</div>
                <p className="mt-1 text-sm leading-relaxed">
                  {g.summary ??
                    (g.guide_status === "pending" ? "Reading the document…" : "No summary (the LLM was unavailable).")}
                </p>
              </div>
            ))}
          </div>
        )}
      </section>

      <section>
        <Heading>How it works</Heading>
        <ol className="mt-2 space-y-2 text-sm text-muted">
          {[
            ["Read", "Your file is split into ~600-character passages. Tables become one labelled line per row."],
            ["Retrieve", "The chosen strategy picks the 5 passages most likely to hold the answer."],
            ["Answer", "The LLM answers only from those passages and cites each claim."],
            [
              "Fall back",
              `If they miss, the LLM reads the whole document (up to ~${budget}k characters) and answers from that. Slower, but still only from your file.`,
            ],
          ].map(([name, text], i) => (
            <li key={name} className="flex gap-3">
              <span className="w-3 shrink-0 text-faint tabular-nums">{i + 1}</span>
              <span>
                <span className="text-ink">{name}.</span> {text}
              </span>
            </li>
          ))}
        </ol>
        <p className="mt-3 text-xs text-faint">
          Answers never come from the model&apos;s own knowledge. Nothing is trained or fine-tuned.
        </p>
      </section>

      {meta && meta.benchmark.length > 0 && (
        <section>
          <Heading>Benchmark · {meta.benchmark[0].n_questions} checked questions</Heading>
          <table className="mt-2 w-full text-xs tabular-nums">
            <thead className="text-faint">
              <tr>
                <th className="py-0.5 text-left font-medium">Strategy</th>
                <th className="py-0.5 text-right font-medium" title="Share of questions whose answer is in the top 5">
                  Found in top 5
                </th>
              </tr>
            </thead>
            <tbody>
              {meta.benchmark.map((r) => (
                <tr key={r.strategy} className={r.strategy === strategy ? "text-ink" : "text-muted"}>
                  <td className="py-0.5">{label(r.strategy)}</td>
                  <td className="py-0.5 text-right">{Math.round(r.recall_at_5 * 100)}%</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="mt-2 text-[11px] text-faint">
            Retrieval only, over 18 ML papers (`make eval-ablation`). A miss here is what triggers the slower
            whole-document read.
          </p>
        </section>
      )}
    </div>
  );
}
