"use client";

import { useRef, type ReactNode } from "react";

import AnswerChart, { type ChartType } from "@/components/AnswerChart";
import { parseTable, renderInline } from "@/lib/markdown";
import { gsap, reducedMotion, stamp, useGSAP } from "@/lib/motion";

export type BlockKind = "paragraph" | "heading" | "bullet" | "numbered" | "table" | "chart";

export interface Segment {
  text: string;
  sources: number[];
  kind?: BlockKind;
  chartType?: ChartType; // for kind "chart"
  heading?: string; // a small label shown above this segment ("Not covered by the document")
  muted?: boolean;
}

/** How many typewriter steps a segment takes. A table or chart appears whole, so it counts as one. */
export const weight = (seg: Segment) => (seg.kind === "table" || seg.kind === "chart" ? 1 : seg.text.length);

/** Animates its element in when it mounts (a list item, a heading, a table). */
function Reveal({
  as: Tag,
  animate,
  vars,
  className,
  children,
}: {
  as: "li" | "h3" | "div";
  animate: boolean;
  vars: gsap.TweenVars;
  className?: string;
  children: ReactNode;
}) {
  const el = useRef<HTMLElement>(null);
  useGSAP(
    () => {
      if (!animate || reducedMotion() || !el.current) return;
      const box = el.current.querySelector("[data-stamp]");
      if (box) stamp(box);
      else gsap.from(el.current, vars);
      const rows = el.current.querySelectorAll("tbody tr");
      if (rows.length) gsap.from(rows, { opacity: 0, x: -14, stagger: 0.06, duration: 0.5, delay: 0.2 });
    },
    { scope: el },
  );
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  return <Tag ref={el as any} className={className}>{children}</Tag>;
}

function AnswerTable({ text, chips, animate }: { text: string; chips: ReactNode; animate: boolean }) {
  const table = parseTable(text);
  if (!table) return <p className="whitespace-pre-wrap">{text}</p>;
  return (
    <Reveal
      as="div"
      animate={animate}
      vars={{ opacity: 0, y: 10, scale: 0.985, duration: 0.5, ease: "power3.out" }}
      className="my-1"
    >
      <div data-stamp className="overflow-x-auto rounded-xl border-2 border-ink bg-card">
        <table className="w-full border-collapse text-left text-sm">
          <thead>
            <tr className="border-b-2 border-ink">
              {table.header.map((h, i) => (
                <th
                  key={i}
                  className={`label px-3.5 py-2 whitespace-nowrap ${table.numeric[i] ? "text-right" : ""}`}
                >
                  {renderInline(h)}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {table.rows.map((row, r) => (
              <tr key={r} className="border-b border-ink/20 transition-colors last:border-0 hover:bg-pop-yellow/40">
                {row.map((cell, i) => (
                  <td key={i} className={`px-3.5 py-2 align-top ${table.numeric[i] ? "text-right font-mono text-[13px] tabular-nums" : ""}`}>
                    {renderInline(cell)}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {chips && <p className="label mt-2 text-right text-faint">Source {chips}</p>}
    </Reveal>
  );
}

interface Props {
  segments: Segment[];
  /** Typewriter position, in `weight` units. */
  shown: number;
  done: boolean;
  animate: boolean;
  /** The citation numbers for a finished segment. */
  chips: (index: number, seg: Segment) => ReactNode;
}

type Group =
  | { type: "single"; index: number }
  | { type: "list"; ordered: boolean; indices: number[] };

/** Consecutive bullet (or numbered) segments become one list. */
function group(segments: Segment[]): Group[] {
  const groups: Group[] = [];
  segments.forEach((seg, index) => {
    const listKind = seg.kind === "bullet" ? "ul" : seg.kind === "numbered" ? "ol" : null;
    const last = groups.at(-1);
    if (listKind && last?.type === "list" && last.ordered === (listKind === "ol") && !seg.heading) {
      last.indices.push(index);
    } else if (listKind) {
      groups.push({ type: "list", ordered: listKind === "ol", indices: [index] });
    } else {
      groups.push({ type: "single", index });
    }
  });
  return groups;
}

/**
 * The answer laid out like a chat app: paragraphs, section headings, bulleted and
 * numbered lists, and tables, typed out in order with citation numbers after each
 * finished block.
 */
export default function AnswerBody({ segments, shown, done, animate, chips }: Props) {
  const starts = segments.map((_, i) => segments.slice(0, i).reduce((n, s) => n + weight(s), 0));
  const visible = (i: number) => Math.min(weight(segments[i]), Math.max(0, shown - starts[i]));
  const typingIndex = done ? -1 : segments.findIndex((s, i) => visible(i) < weight(s));

  function inline(i: number) {
    const seg = segments[i];
    const n = visible(i);
    const complete = n === weight(seg);
    return (
      <>
        {renderInline(seg.text.slice(0, n), !complete)}
        {complete && chips(i, seg)}
      </>
    );
  }
  const caret = (i: number) => (i === typingIndex ? "caret" : "");
  const label = (seg: Segment) =>
    seg.heading && <p className="label mt-6 mb-1.5 inline-block rounded-md border-2 border-ink px-2 py-0.5">{seg.heading}</p>;

  return (
    <div className="space-y-3">
      {group(segments).map((g, gi) => {
        if (g.type === "list") {
          const shownItems = g.indices.filter((i) => visible(i) > 0 || i === 0);
          if (shownItems.length === 0) return null;
          const ListTag = g.ordered ? "ol" : "ul";
          return (
            <div key={gi}>
              {label(segments[g.indices[0]])}
              <ListTag
                className={`space-y-1.5 pl-7 marker:font-mono marker:font-bold marker:text-ink ${g.ordered ? "list-[decimal-leading-zero] marker:text-[13px]" : "list-[square]"}`}
              >
                {shownItems.map((i) => (
                  <Reveal
                    key={i}
                    as="li"
                    animate={animate}
                    vars={{ opacity: 0, x: -14, duration: 0.45, ease: "expo.out" }}
                    className={`pl-1 ${caret(i)} ${segments[i].muted ? "text-muted" : ""}`}
                  >
                    {inline(i)}
                  </Reveal>
                ))}
              </ListTag>
            </div>
          );
        }
        const i = g.index;
        const seg = segments[i];
        if (visible(i) === 0 && i > 0) return null;
        if (seg.kind === "chart") {
          return (
            <div key={gi}>
              {label(seg)}
              <Reveal as="div" animate={animate} vars={{ opacity: 0, y: 12, duration: 0.6, ease: "power3.out" }}>
                <AnswerChart
                  text={seg.text}
                  type={seg.chartType ?? "bar"}
                  chips={chips(i, seg)}
                  animate={animate}
                  table={<AnswerTable text={seg.text} chips={null} animate={false} />}
                />
              </Reveal>
            </div>
          );
        }
        if (seg.kind === "table") {
          return (
            <div key={gi}>
              {label(seg)}
              <AnswerTable text={seg.text} chips={chips(i, seg)} animate={animate} />
            </div>
          );
        }
        if (seg.kind === "heading") {
          return (
            <Reveal
              key={gi}
              as="h3"
              animate={animate}
              vars={{ opacity: 0, x: -20, duration: 0.6, ease: "expo.out" }}
              className={`mt-3 border-b-2 border-ink pb-1 text-[17px] font-bold tracking-tight uppercase first:mt-0 ${caret(i)}`}
            >
              {renderInline(seg.text.slice(0, visible(i)), visible(i) < weight(seg))}
            </Reveal>
          );
        }
        return (
          <div key={gi}>
            {label(seg)}
            <p className={`${caret(i)} ${seg.muted ? "text-muted" : ""}`}>{inline(i)}</p>
          </div>
        );
      })}
    </div>
  );
}
