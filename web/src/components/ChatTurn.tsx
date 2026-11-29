"use client";

import { ChevronRight, Plus, SearchX, TriangleAlert } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";

import AnswerBody, { weight, type Segment } from "@/components/AnswerBody";
import CitationBubble from "@/components/CitationBubble";
import CompareTable from "@/components/CompareTable";
import CountUp from "@/components/CountUp";
import Evidence from "@/components/Evidence";
import Steps from "@/components/Steps";
import type { QueryResponse } from "@/lib/api";
import { drawIn, exit, gsap, POP, reducedMotion, scramble, stamp, useGSAP } from "@/lib/motion";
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
  const claims: Segment[] = r.claims.map((c) => ({
    text: c.text,
    sources: c.sources,
    kind: c.kind,
    chartType: c.chart_type ?? undefined,
  }));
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
    <p className="text-xs leading-6 text-muted">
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
              <span className="rounded-md border border-ink bg-card px-1.5 py-0.5 font-mono text-[11px]">{q}</span>
            </span>
          ))}
        </>
      )}
    </p>
  );
}

/**
 * The assistant's mark: a black square that drops in with the turn, and turns a
 * quarter at a time while the answer is being found, settling square when it is done.
 */
function Avatar({ thinking }: { thinking: boolean }) {
  const el = useRef<HTMLDivElement>(null);
  useGSAP(
    () => {
      if (reducedMotion()) return;
      gsap.from(el.current, { scale: 0, rotate: -90, duration: 0.7, ease: "back.out(2.2)", delay: 0.15 });
    },
    { scope: el },
  );
  useEffect(() => {
    if (!thinking || reducedMotion() || !el.current) return;
    const node = el.current;
    const spin = gsap.to(node, { rotate: "+=90", duration: 0.55, ease: "expo.inOut", repeat: -1, repeatDelay: 0.25, delay: 0.9 });
    return () => {
      spin.kill();
      // Roll on to the next full turn so the mark ends upright, instead of snapping back.
      const r = Number(gsap.getProperty(node, "rotate"));
      gsap.to(node, { rotate: Math.ceil(r / 360) * 360, duration: 0.6, ease: "back.out(1.8)" });
    };
  }, [thinking]);
  return (
    <div
      ref={el}
      className="grid h-8 w-8 shrink-0 place-items-center rounded-lg bg-ink text-[14px] font-bold text-card"
      aria-hidden
    >
      G
    </div>
  );
}

/** A citation number that pops in when its sentence finishes typing. */
function CitationChip({ n, open, onClick }: { n: number; open: boolean; onClick: (anchor: HTMLElement) => void }) {
  const el = useRef<HTMLButtonElement>(null);
  useGSAP(() => {
    if (reducedMotion()) return;
    gsap.from(el.current, { scale: 0, rotate: -45, duration: 0.5, ease: "back.out(3)", delay: 0.05 * (n % 5) });
  });
  return (
    <sup>
      <button
        ref={el}
        type="button"
        onClick={(e) => onClick(e.currentTarget)}
        data-press="0"
        data-color="pink"
        className={`ml-1 inline-block min-w-[1.25rem] rounded-md border-2 border-ink px-1 font-mono text-[10px] leading-[14px] font-bold ${
          open ? "bg-pop-pink text-ink" : "bg-card text-ink"
        }`}
        aria-label={`Citation ${n}`}
        aria-expanded={open}
      >
        {n}
      </button>
    </sup>
  );
}

/** While the answer is found: a status line that resolves out of block characters, and a loader. */
function Thinking({ turn }: { turn: Turn }) {
  const root = useRef<HTMLDivElement>(null);
  const text = `${turn.compare ? "Trying all three strategies" : `Searching with ${turn.strategyLabel.toLowerCase()}`} over ${
    turn.sourceCount
  } source${turn.sourceCount === 1 ? "" : "s"}${turn.generate ? " and writing an answer" : ""}`;
  useGSAP(
    () => {
      scramble(root.current?.querySelector("[data-status]"), text, 1);
      if (reducedMotion()) return;
      // A wave of colour runs along the cells (each its own colour) while the answer is found.
      const colours = [POP.yellow, POP.pink, POP.blue, POP.green];
      gsap.utils.toArray<HTMLElement>("[data-cell]").forEach((cell, i) =>
        gsap.fromTo(
          cell,
          { backgroundColor: "rgba(255, 255, 255, 0)" },
          { backgroundColor: colours[i], duration: 0.45, delay: i * 0.22, repeat: -1, yoyo: true, ease: "sine.inOut" },
        ),
      );
    },
    { scope: root },
  );
  return (
    <div ref={root} className="flex items-center gap-3 pt-1.5">
      <span className="flex gap-1" aria-hidden>
        {[0, 1, 2, 3].map((i) => (
          <span key={i} data-cell className="h-3 w-3 rounded-[4px] border-2 border-ink" />
        ))}
      </span>
      <span data-status className="font-mono text-[12.5px] text-muted">
        {text}
      </span>
    </div>
  );
}

const secs = (x: number) => `${x.toFixed(x < 0.1 ? 2 : 1)} s`;

/**
 * How the answer was found: the strategy and step timings, how the question was understood,
 * the Compare table and the retrieved passages. Folded away by default under a dashed rule, so
 * it is never mistaken for part of the answer; one click unfolds it (and folds it again).
 */
function RetrievalDetails({ turn, result }: { turn: Turn; result: QueryResponse }) {
  const [open, setOpen] = useState(false);
  const [showEvidence, setShowEvidence] = useState(false);
  const body = useRef<HTMLDivElement>(null);
  const chevron = useRef<SVGSVGElement>(null);
  const evidence = useRef<HTMLDivElement>(null);
  const plus = useRef<SVGSVGElement>(null);

  const toggle = () =>
    open ? exit(body.current, { height: 0, opacity: 0, duration: 0.3, ease: "power2.inOut" }, () => setOpen(false)) : setOpen(true);

  // Unfolding: the panel grows to its height, then its rows fade up one after another.
  useGSAP(
    () => {
      if (reducedMotion()) {
        gsap.set(chevron.current, { rotate: open ? 90 : 0 });
        return;
      }
      gsap.to(chevron.current, { rotate: open ? 90 : 0, duration: 0.45, ease: "power3.inOut" });
      if (!open || !body.current) return;
      gsap.fromTo(
        body.current,
        { height: 0, opacity: 0 },
        { height: "auto", opacity: 1, duration: 0.55, ease: "power3.inOut", clearProps: "height,opacity" },
      );
      gsap.from(body.current.querySelectorAll("[data-detail]"), { y: 8, opacity: 0, stagger: 0.06, duration: 0.45, delay: 0.2 });
    },
    { dependencies: [open] },
  );
  // The passages toggle's plus turns into a cross, and the passages unfold.
  useGSAP(
    () => {
      if (reducedMotion()) return void gsap.set(plus.current, { rotate: showEvidence ? 45 : 0 });
      gsap.to(plus.current, { rotate: showEvidence ? 45 : 0, duration: 0.45, ease: "back.out(2.5)" });
      if (!showEvidence || !evidence.current) return;
      gsap.from(evidence.current, { height: 0, opacity: 0, duration: 0.55, ease: "expo.out", clearProps: "height" });
      gsap.from(evidence.current.querySelectorAll("[data-passage]"), { x: -14, opacity: 0, stagger: 0.04, duration: 0.45, delay: 0.1 });
    },
    { dependencies: [showEvidence, open] },
  );

  const hint = [
    turn.comparison ? "3 strategies compared" : result.strategy_label,
    secs(result.seconds),
    result.answered_from === "document" ? "read the whole document" : null,
  ]
    .filter(Boolean)
    .join(" · ");

  return (
    <div className="border-t-2 border-dashed border-ink/25 pt-2">
      <button
        type="button"
        onClick={toggle}
        aria-expanded={open}
        className="flex w-full items-center gap-2 rounded-lg px-1.5 py-1 text-left transition-colors duration-300 hover:bg-pop-yellow/40"
      >
        <ChevronRight ref={chevron} size={14} strokeWidth={2.5} className="shrink-0" />
        <span className="label">How this answer was found</span>
        <span className="min-w-0 truncate font-mono text-[11px] text-faint">{hint}</span>
      </button>
      {open && (
        <div ref={body} className="overflow-hidden">
          <div className="mt-2 space-y-2.5 rounded-xl border-2 border-dashed border-ink/30 bg-surface/40 p-3">
            {result.answered_from === "document" && (
              <p data-detail className="text-xs text-muted">
                The top passages from {result.strategy_label} did not answer this, so the answer was found by reading{" "}
                {result.fallback?.truncated ? "the full pages around them" : "the whole document"}.
              </p>
            )}
            {result.fallback?.error && (
              <p data-detail className="text-xs text-muted">
                {result.fallback.error}
              </p>
            )}
            <div data-detail>
              <Understood result={result} typed={turn.question} />
            </div>
            <div data-detail>
              <Steps result={result} />
            </div>
            {turn.comparison && (
              <div data-detail className="pt-1">
                <CompareTable rows={turn.comparison} chosen={turn.strategy} />
              </div>
            )}
            <div data-detail>
              <button
                type="button"
                data-press="0"
                data-color="orange"
                onClick={() => setShowEvidence(!showEvidence)}
                className={`label flex items-center gap-2 rounded-lg border-2 border-ink px-2.5 py-1 ${showEvidence ? "bg-ink text-card" : "bg-card"}`}
                aria-expanded={showEvidence}
              >
                <Plus ref={plus} size={13} strokeWidth={3} />
                Retrieved passages
              </button>
              {showEvidence && (
                <div ref={evidence} className="overflow-hidden pt-2">
                  <Evidence result={result} />
                </div>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

export default function ChatTurn({ turn, animate, onGrow }: { turn: Turn; animate: boolean; onGrow: () => void }) {
  // The open citation: its number, and the button it was opened from (the bubble anchors there).
  const [cited, setCited] = useState<{ n: number; key: string; anchor: HTMLElement } | null>(null);
  const closeCitation = useCallback(() => setCited(null), []);
  const reply = replyFor(turn);
  const total = reply ? reply.segments.reduce((n, s) => n + weight(s), 0) : 0;
  const { shown, done } = useTypewriter(total, animate && reply !== null);
  const running = !turn.result && !turn.error;
  const citation = cited ? turn.result?.sources.find((s) => s.number === cited.n) : undefined;

  // Keep the newest text in view while it types.
  useEffect(() => {
    onGrow();
  }, [shown, done, onGrow]);

  const Icon = reply?.kind === "error" ? TriangleAlert : SearchX;
  const root = useRef<HTMLDivElement>(null);
  const hasReply = reply !== null;
  const finished = Boolean(turn.result && done);

  // The question slides in from the right; the "searching" line fades up under it.
  useGSAP(
    () => {
      if (reducedMotion()) return;
      gsap.from("[data-question-wrap]", { x: 60, opacity: 0, duration: 0.7, ease: "expo.out" });
      stamp(root.current?.querySelector("[data-question]") ?? null, 0, { delay: 0.1 });
      gsap.from("[data-thinking]", { y: 8, opacity: 0, duration: 0.5, delay: 0.3 });
    },
    { scope: root },
  );
  // The reply arrives.
  useGSAP(
    () => {
      if (!hasReply || !animate || reducedMotion()) return;
      gsap.from("[data-reply]", { y: 12, opacity: 0, duration: 0.6 });
      drawIn(root.current?.querySelector("[data-lead-icon]"));
    },
    { scope: root, dependencies: [hasReply] },
  );
  // Once the text has typed out: the calculator, the notes and the timings stagger in.
  useGSAP(
    () => {
      if (!finished || !animate || reducedMotion()) return;
      const tl = gsap.timeline();
      const calc = root.current?.querySelector("[data-calc]");
      if (calc) tl.add(() => stamp(calc));
      tl.from("[data-calc-row]", { x: -16, opacity: 0, stagger: 0.08, duration: 0.5 }, calc ? 0.2 : 0);
      tl.from("[data-after] > *", { y: 12, opacity: 0, stagger: 0.07, duration: 0.55 }, "-=0.3");
    },
    { scope: root, dependencies: [finished] },
  );

  return (
    <div ref={root} className="space-y-6">
      <div data-question-wrap className="flex flex-col items-end">
        <span className="label mb-1.5 text-faint">You</span>
        <div
          data-question
          className="max-w-[85%] rounded-2xl rounded-br-md border-2 border-ink bg-card px-4 py-2.5 leading-relaxed whitespace-pre-wrap"
        >
          {turn.question}
        </div>
      </div>

      <div className="flex gap-4">
        <Avatar thinking={running} />
        <div className="min-w-0 flex-1">
          {running && (
            <div data-thinking>
              <Thinking turn={turn} />
            </div>
          )}

          {reply && (
            <div data-reply className="text-[15.5px] leading-7">
              {(reply.kind === "not_found" || reply.kind === "error") && (
                <p className="mb-2 inline-flex items-center gap-2 rounded-lg border-2 border-ink bg-card px-2.5 py-1 font-bold uppercase">
                  <span data-lead-icon className="inline-flex">
                    <Icon size={15} strokeWidth={2.5} />
                  </span>
                  <span className="text-[13px]">{reply.lead}</span>
                </p>
              )}
              <div className={reply.kind === "info" || reply.kind === "error" ? "text-muted" : ""}>
                <AnswerBody
                  segments={reply.segments}
                  shown={shown}
                  done={done}
                  animate={animate}
                  chips={(i, seg) =>
                    seg.sources.map((n) => {
                      const key = `${i}-${n}`;
                      const open = cited?.key === key;
                      return (
                        <CitationChip
                          key={n}
                          n={n}
                          open={open}
                          onClick={(anchor) => setCited(open ? null : { n, key, anchor })}
                        />
                      );
                    })
                  }
                />
              </div>
            </div>
          )}

          {turn.result && done && turn.result.calculations.length > 0 && (
            <div data-calc className="mt-5 overflow-hidden rounded-xl border-2 border-ink bg-card">
              <p className="label border-b-2 border-ink px-4 py-1.5">Calculator</p>
              <ul className="space-y-1 px-4 pt-2.5 font-mono text-[12.5px] leading-relaxed">
                {turn.result.calculations.map((c) => (
                  <li key={c.name} data-calc-row className="break-words">
                    <span className="text-muted">{c.name.replace(/_/g, " ")}</span> = {c.expression}{" "}
                    = <CountUp value={String(c.value)} duration={animate ? 1.1 : 0} className="rounded bg-ink px-1 font-bold text-card" />
                  </li>
                ))}
              </ul>
              <p className="px-4 pt-1.5 pb-2.5 text-[11px] text-faint">
                The model wrote these expressions from your document; the app computed them exactly.
              </p>
            </div>
          )}

          {citation && cited && (
            <CitationBubble citation={citation} anchor={cited.anchor} onClose={closeCitation} />
          )}

          {turn.result && done && (
            <div data-after className="mt-5">
              <RetrievalDetails turn={turn} result={turn.result} />
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
