/**
 * The little Markdown an answer may use: **bold**, *italic* and `code` inside a block,
 * and whole pipe tables. Deliberately tiny (no HTML, no links), because answer text is
 * model output and only these shapes are asked for.
 *
 * `partial` is for text that is still being typed out: a marker that has opened but not
 * closed yet formats the rest of the text, so "**Semes" shows as bold while it types
 * instead of flashing the asterisks. In finished text an unmatched marker is shown as it is.
 */
import type { ReactNode } from "react";

type Mark = "strong" | "em" | "code";

const MARKERS: { token: string; mark: Mark }[] = [
  { token: "**", mark: "strong" },
  { token: "`", mark: "code" },
  { token: "*", mark: "em" },
];

function count(text: string, token: string) {
  // Single "*": ignore "**" and a "*" with spaces on both sides (multiplication).
  if (token === "*") return text.replace(/\*\*/g, "").replace(/\s\*\s/g, " ").split("*").length - 1;
  return text.split(token).length - 1;
}

export function renderInline(text: string, partial = false): ReactNode[] {
  // In finished text, a marker that appears an odd number of times is literal.
  const usable = new Set(MARKERS.filter((m) => partial || count(text, m.token) % 2 === 0).map((m) => m.token));
  const out: ReactNode[] = [];
  const open: Mark[] = [];
  let buffer = "";
  let key = 0;

  const flush = () => {
    if (!buffer) return;
    let node: ReactNode = buffer;
    for (const mark of [...open].reverse()) {
      const k = key++;
      node =
        mark === "strong" ? (
          <strong key={k} className="bg-[linear-gradient(transparent_62%,var(--surface)_62%)] font-bold text-ink">
            {node}
          </strong>
        ) : mark === "em" ? (
          <em key={k}>{node}</em>
        ) : (
          <code key={k} className="rounded-md border border-ink bg-surface px-1 py-px font-mono text-[0.85em]">
            {node}
          </code>
        );
    }
    out.push(typeof node === "string" ? <span key={key++}>{node}</span> : node);
    buffer = "";
  };

  for (let i = 0; i < text.length; ) {
    const inCode = open.includes("code");
    const marker = MARKERS.find(
      (m) => usable.has(m.token) && text.startsWith(m.token, i) && (!inCode || m.mark === "code"),
    );
    // A single "*" only counts when it hugs a word ("*term*"), not in "3 * 4".
    const hugs =
      marker?.mark !== "em" ||
      (open.includes("em") ? /\S/.test(text[i - 1] ?? "") : /\S/.test(text[i + 1] ?? ""));
    if (marker && hugs) {
      flush();
      const at = open.indexOf(marker.mark);
      if (at >= 0) open.splice(at, 1);
      else open.push(marker.mark);
      i += marker.token.length;
    } else {
      buffer += text[i];
      i += 1;
    }
  }
  flush();
  return out;
}

export interface Table {
  header: string[];
  rows: string[][];
  numeric: boolean[]; // per column: right-align when every body cell is a number
}

const cells = (line: string) =>
  line
    .trim()
    .replace(/^\|/, "")
    .replace(/\|$/, "")
    .split("|")
    .map((c) => c.trim());

/** A Markdown pipe table, or null when the text is not one. */
export function parseTable(text: string): Table | null {
  const lines = text
    .split("\n")
    .map((l) => l.trim())
    .filter((l) => l.startsWith("|") || l.includes("|"));
  if (lines.length < 2) return null;
  const isSeparator = (l: string) => cells(l).every((c) => /^:?-{2,}:?$/.test(c));
  const header = cells(lines[0]);
  const rows = lines.slice(1).filter((l) => !isSeparator(l)).map(cells);
  if (rows.length === 0) return null;
  const width = header.length;
  const padded = rows.map((r) => Array.from({ length: width }, (_, i) => r[i] ?? ""));
  const numeric = header.map((_, i) =>
    padded.every((r) => /^[-+]?[\d,.]+\s*%?$/.test(r[i].replace(/[*≈~]/g, "")) || r[i] === ""),
  );
  return { header, rows: padded, numeric };
}
