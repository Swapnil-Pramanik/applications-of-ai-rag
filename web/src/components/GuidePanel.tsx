"use client";

import type { Algorithm, Family, Meta, Source } from "@/lib/api";

interface Props {
  meta: Meta | null;
  guides: Source[];
  algorithm: string;
  generate: boolean;
  compare: boolean;
  onAlgorithm: (key: string) => void;
  onGenerate: (on: boolean) => void;
  onCompare: (on: boolean) => void;
}

const FAMILIES: { family: Family; title: string; blurb: string }[] = [
  { family: "uninformed", title: "Uninformed", blurb: "No idea where the answer is: opens nodes in a fixed order." },
  { family: "informed", title: "Informed", blurb: "A heuristic estimates which branch is most promising." },
  { family: "local", title: "Local", blurb: "Moves between neighbouring passages; can get stuck." },
];

const FALLBACK: Algorithm[] = [{ key: "best_first", label: "Greedy best-first search", family: "informed" }];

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
      <span className={`absolute top-0.5 left-0.5 h-4 w-4 rounded-full bg-bg shadow-sm transition-transform ${on ? "translate-x-4" : ""}`} />
    </button>
  );
}

export default function GuidePanel(props: Props) {
  const { meta, guides, algorithm, generate, compare } = props;
  const algorithms = meta?.algorithms ?? FALLBACK;
  const label = (key: string) => algorithms.find((a) => a.key === key)?.label ?? key;
  const settings = [...new Set((meta?.benchmark ?? []).map((r) => r.setting))];

  return (
    <div className="space-y-8">
      <section className="space-y-3">
        <Heading>Search algorithm</Heading>
        {FAMILIES.map(({ family, title, blurb }) => (
          <fieldset key={family}>
            <legend className="text-sm font-medium">{title}</legend>
            <p className="text-xs text-faint">{blurb}</p>
            <div className="mt-1.5 space-y-1">
              {algorithms
                .filter((a) => a.family === family)
                .map((a) => (
                  <label key={a.key} className="flex cursor-pointer items-center gap-2 text-sm">
                    <input
                      type="radio"
                      name="algorithm"
                      value={a.key}
                      checked={algorithm === a.key}
                      onChange={() => props.onAlgorithm(a.key)}
                      className="accent-[var(--ink)]"
                    />
                    <span className={algorithm === a.key ? "text-ink" : "text-muted"}>{a.label}</span>
                  </label>
                ))}
            </div>
          </fieldset>
        ))}
        <div className="flex items-center justify-between gap-3 pt-2 text-sm">
          <span className="text-muted">
            Compare all five
            <span className="block text-xs text-faint">Also runs every search (no extra LLM calls)</span>
          </span>
          <Switch on={compare} label="Compare all five algorithms" onChange={props.onCompare} />
        </div>
        <div className="flex items-center justify-between gap-3 text-sm">
          <span className="text-muted">
            Write answers
            <span className="block text-xs text-faint">Off: search only, no API use</span>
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
            {guides.map((s) => (
              <div key={s.filename}>
                <div className="truncate text-xs text-faint">{s.filename}</div>
                <p className="mt-1 text-sm leading-relaxed">
                  {s.summary ?? (s.guide_status === "pending" ? "Reading the document…" : "No summary (the LLM was unavailable).")}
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
            ["Tree", "Your files become a tree: notebook → document → 10-page section → page → passage."],
            ["Search", "The chosen algorithm walks the tree and returns 5 passages, counting the nodes it expands."],
            [
              "Heuristic",
              "Informed and local search score a node by meaning (embedding similarity) plus rare shared keywords.",
            ],
            ["Answer", "The LLM answers from those passages with citations. If they miss, it says so and adds its own answer."],
          ].map(([name, text], i) => (
            <li key={name} className="flex gap-3">
              <span className="w-3 shrink-0 text-faint tabular-nums">{i + 1}</span>
              <span>
                <span className="text-ink">{name}.</span> {text}
              </span>
            </li>
          ))}
        </ol>
        <p className="mt-3 text-xs text-faint">Nothing is trained or fine-tuned; all models are used as-is.</p>
      </section>

      {settings.length > 0 && (
        <section>
          <Heading>Benchmark · 60 checked questions</Heading>
          {settings.map((setting) => (
            <div key={setting} className="mt-3">
              <p className="text-xs text-muted">Searching {setting}</p>
              <table className="mt-1 w-full text-xs tabular-nums">
                <thead className="text-faint">
                  <tr>
                    <th className="py-0.5 text-left font-medium">Algorithm</th>
                    <th className="py-0.5 text-right font-medium">Found</th>
                    <th className="py-0.5 text-right font-medium">Expanded</th>
                  </tr>
                </thead>
                <tbody>
                  {meta!.benchmark
                    .filter((r) => r.setting === setting)
                    .map((r) => (
                      <tr key={r.algorithm} className={r.algorithm === algorithm ? "text-ink" : "text-muted"}>
                        <td className="py-0.5">{label(r.algorithm)}</td>
                        <td className="py-0.5 text-right">
                          {r.found}/{r.n}
                        </td>
                        <td className="py-0.5 text-right">{Math.round(r.mean_expanded).toLocaleString("en-US")}</td>
                      </tr>
                    ))}
                </tbody>
              </table>
            </div>
          ))}
          <p className="mt-2 text-[11px] text-faint">
            Found = the 5 passages contain the verified answer text. From <code>make eval-search</code>.
          </p>
        </section>
      )}
    </div>
  );
}
