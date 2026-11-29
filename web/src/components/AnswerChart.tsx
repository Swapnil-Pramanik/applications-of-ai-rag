"use client";

import { BarChart3, Table2 } from "lucide-react";
import { useEffect, useId, useRef, useState, type ReactNode } from "react";

import { parseTable } from "@/lib/markdown";
import { gsap, POP, reducedMotion, useGSAP } from "@/lib/motion";

export type ChartType = "bar" | "line" | "pie";

interface Series {
  name: string;
  values: number[];
  estimated: boolean[]; // "≈62": read off a chart's axis in the document, not printed there
}
interface ChartData {
  labelHeader: string;
  labels: string[];
  series: Series[];
}

/** "**160**", "≈62", "1,200", "45%" → 160, 62, 1200, 45. Null when the cell is not a number. */
function cellNumber(cell: string): { value: number; estimated: boolean } | null {
  const estimated = /[≈~]/.test(cell);
  const bare = cell
    .replace(/[*_`≈~$€£¥%\s]/g, "")
    .replace(/(USD|INR|Rs\.?|bn|m|k)$/i, "")
    .replace(/,/g, "");
  if (!/^-?(\d+\.?\d*|\.\d+)$/.test(bare)) return null;
  return { value: Number(bare), estimated };
}

/** The Markdown table as chart data: first column labels, every all-numeric column a series. */
export function chartData(text: string): ChartData | null {
  const table = parseTable(text);
  if (!table || table.rows.length < 2 || table.header.length < 2) return null;
  const series: Series[] = [];
  for (let col = 1; col < table.header.length; col++) {
    const cells = table.rows.map((row) => cellNumber(row[col]));
    if (cells.every((c) => c !== null)) {
      series.push({
        name: table.header[col].replace(/\*/g, ""),
        values: cells.map((c) => c!.value),
        estimated: cells.map((c) => c!.estimated),
      });
    }
  }
  if (series.length === 0) return null;
  return { labelHeader: table.header[0].replace(/\*/g, ""), labels: table.rows.map((r) => r[0].replace(/\*/g, "")), series };
}

const COLOURS = [POP.blue, POP.pink, POP.yellow, POP.green, POP.orange];
// At rest: black and white. Series are told apart by fill (solid, hatched, white) or dash.
const REST_GREYS = ["#0a0a0a", "#5c5c5c", "#9a9a9a", "#c8c8c8", "#ececec"];
const DASHES = ["", "7 5", "2 5", "12 4 2 4"];

const fmt = (v: number) =>
  Math.abs(v) >= 10000 ? `${+(v / 1000).toFixed(1)}k` : `${+v.toFixed(Math.abs(v) < 10 && v % 1 ? 2 : 1)}`;

/**
 * Round axis ticks up to just above the maximum. Bars start at 0 (a bar's length only
 * means something from zero); a line starts just below its lowest value, so a trend
 * between 60 and 85 is not squashed into the top of the chart.
 */
function ticks(min: number, max: number, fromZero: boolean): number[] {
  const lo = fromZero ? Math.min(0, min) : min - (max - min) * 0.15;
  const span = max - lo || Math.abs(max) || 1;
  const raw = span / 4;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw) ?? 10 * mag;
  const start = Math.floor(lo / step) * step;
  const out: number[] = [];
  for (let t = start; t <= max + step * 0.999; t += step) out.push(+t.toFixed(10));
  return out;
}

interface Tip {
  x: number;
  y: number;
  text: string;
}

/**
 * A bar, line or pie chart of an answer's numbers, drawn as SVG (no chart library).
 * Black and white at rest; the mark under the pointer fills with colour and shows its
 * value. Bars grow, lines draw themselves and pie slices sweep in when it appears.
 * "Table" switches to the same numbers as a table.
 */
export default function AnswerChart({
  text,
  type,
  chips,
  table,
  animate,
}: {
  text: string;
  type: ChartType;
  chips: ReactNode;
  table: ReactNode;
  animate: boolean;
}) {
  const data = chartData(text);
  const [asTable, setAsTable] = useState(false);
  const [hover, setHover] = useState<string | null>(null);
  const [tip, setTip] = useState<Tip | null>(null);
  const [width, setWidth] = useState(640);
  const box = useRef<HTMLDivElement>(null);
  const svg = useRef<SVGSVGElement>(null);
  const id = useId().replace(/:/g, "");

  // Draw at the real width, so text stays a readable size on a phone.
  useEffect(() => {
    const el = box.current;
    if (!el) return;
    // The card's border (2 x 2 px) and the chart's side padding (2 x 4 px) are not drawable.
    const observer = new ResizeObserver(([entry]) => setWidth(Math.max(260, Math.round(entry.contentRect.width) - 12)));
    observer.observe(el);
    return () => observer.disconnect();
  }, []);

  useGSAP(
    () => {
      if (!animate || asTable || reducedMotion() || !svg.current) return;
      const s = svg.current;
      gsap.from(s.querySelectorAll("[data-bar]"), {
        scaleY: 0,
        transformOrigin: "50% 100%",
        duration: 0.9,
        ease: "expo.out",
        stagger: 0.05,
      });
      // Lines are revealed left to right by a growing clip (DrawSVG would replace their dash
      // pattern, which is how the series are told apart in black and white).
      gsap.from(s.querySelectorAll("[data-reveal]"), { attr: { width: 0 }, duration: 1.2, ease: "power2.inOut" });
      gsap.from(s.querySelectorAll("[data-point]"), {
        scale: 0,
        transformOrigin: "50% 50%",
        duration: 0.45,
        ease: "back.out(3)",
        stagger: 0.04,
        delay: 0.5,
      });
      gsap.from(s.querySelectorAll("[data-slice]"), { drawSVG: "0%", duration: 0.7, ease: "power2.inOut", stagger: 0.12 });
      gsap.from(s.querySelectorAll("[data-value], [data-legend]"), { opacity: 0, y: 4, duration: 0.5, stagger: 0.03, delay: 0.45 });
    },
    { scope: box, dependencies: [asTable] },
  );

  if (!data) return <>{table}</>;
  const kind: ChartType = type === "pie" && (data.series[0].values.some((v) => v < 0) || data.labels.length > 8) ? "bar" : type;
  const anyEstimate = data.series.some((s) => s.estimated.some(Boolean));
  const show = (key: string, x: number, y: number, label: string, s: Series, i: number) => {
    setHover(key);
    setTip({ x, y, text: `${label}${data.series.length > 1 || kind === "pie" ? ` · ${s.name}` : ""}: ${s.estimated[i] ? "≈" : ""}${fmt(s.values[i])}` });
  };
  const clear = () => {
    setHover(null);
    setTip(null);
  };

  const W = width;
  // A pie's legend sits beside the donut, or under it on a narrow screen.
  const narrow = W < 520;
  const pieR = narrow ? Math.min(100, W / 2 - 16) : 106;
  const legendTop = narrow ? pieR * 2 + 40 : 22;
  const H = kind === "pie" ? (narrow ? legendTop + data.labels.length * 24 : 240) : 260;
  let body: ReactNode;

  if (kind === "pie") {
    const s = data.series[0];
    const total = s.values.reduce((a, b) => a + b, 0) || 1;
    const R = pieR;
    const cx = narrow ? W / 2 : R + 24;
    const cy = narrow ? R + 14 : H / 2;
    const STROKE = Math.max(22, R * 0.42);
    // Where each slice starts, clockwise from 12 o'clock.
    const starts = s.values.map((_, i) => -Math.PI / 2 + (s.values.slice(0, i).reduce((a, b) => a + b, 0) / total) * Math.PI * 2);
    body = (
      <g>
        {s.values.map((v, i) => {
          const sweep = (v / total) * Math.PI * 2;
          const gap = s.values.length > 1 ? Math.min(0.03, sweep / 4) : 0;
          const a0 = starts[i] + gap;
          const a1 = starts[i] + sweep - gap;
          const r = R - STROKE / 2;
          const p0 = [cx + r * Math.cos(a0), cy + r * Math.sin(a0)];
          const p1 = [cx + r * Math.cos(a1), cy + r * Math.sin(a1)];
          const mid = (a0 + a1) / 2;
          const key = `0-${i}`;
          const d =
            sweep >= Math.PI * 2 - 0.001
              ? `M ${cx} ${cy - r} A ${r} ${r} 0 1 1 ${cx - 0.01} ${cy - r}`
              : `M ${p0[0]} ${p0[1]} A ${r} ${r} 0 ${a1 - a0 > Math.PI ? 1 : 0} 1 ${p1[0]} ${p1[1]}`;
          return (
            <path
              key={i}
              data-slice
              d={d}
              fill="none"
              strokeWidth={hover === key ? STROKE + 6 : STROKE}
              stroke={hover === key ? COLOURS[i % COLOURS.length] : REST_GREYS[i % REST_GREYS.length]}
              className="cursor-pointer transition-[stroke,stroke-width] duration-300"
              onMouseEnter={() => show(key, cx + R * Math.cos(mid), cy + R * Math.sin(mid), data.labels[i], s, i)}
              onMouseLeave={clear}
            >
              <title>{`${data.labels[i]}: ${fmt(v)} (${Math.round((v / total) * 100)}%)`}</title>
            </path>
          );
        })}
        {s.values.map((v, i) => {
          const y = legendTop + i * 24;
          const x = narrow ? 8 : cx + R + 28;
          const key = `0-${i}`;
          return (
            <g key={`l${i}`} data-legend onMouseEnter={() => setHover(key)} onMouseLeave={clear} className="cursor-default">
              <rect
                x={x}
                y={y - 10}
                width={14}
                height={14}
                rx={3}
                fill={hover === key ? COLOURS[i % COLOURS.length] : REST_GREYS[i % REST_GREYS.length]}
                stroke="#0a0a0a"
                strokeWidth={1.5}
                className="transition-[fill] duration-300"
              />
              <text x={x + 22} y={y + 1} className="fill-ink text-[12px]">
                {data.labels[i].length > 20 ? `${data.labels[i].slice(0, 19)}…` : data.labels[i]}
              </text>
              <text x={W - 8} y={y + 1} textAnchor="end" className="fill-ink font-mono text-[11px] font-semibold">
                {s.estimated[i] ? "≈" : ""}
                {fmt(v)} · {Math.round((v / total) * 100)}%
              </text>
            </g>
          );
        })}
      </g>
    );
  } else {
    const L = 46;
    const R = 12;
    const T = 14;
    const B = 34;
    const all = data.series.flatMap((s) => s.values);
    const yTicks = ticks(Math.min(...all), Math.max(...all), kind === "bar");
    const lo = yTicks[0];
    const hi = yTicks[yTicks.length - 1];
    const y = (v: number) => T + (1 - (v - lo) / (hi - lo || 1)) * (H - T - B);
    const n = data.labels.length;
    const band = (W - L - R) / n;
    const chars = Math.max(3, Math.floor(band / 7.5));
    const zero = y(Math.max(lo, 0));
    body = (
      <g>
        <defs>
          <pattern id={`hatch-${id}`} width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
            <rect width="6" height="6" fill="#ffffff" />
            <line x1="0" y1="0" x2="0" y2="6" stroke="#0a0a0a" strokeWidth="2.5" />
          </pattern>
          <clipPath id={`reveal-${id}`}>
            <rect data-reveal x={0} y={0} width={W} height={H} />
          </clipPath>
        </defs>
        {yTicks.map((t) => (
          <g key={t}>
            <line x1={L} x2={W - R} y1={y(t)} y2={y(t)} stroke="#0a0a0a" strokeOpacity={0.1} />
            <text x={L - 8} y={y(t) + 4} textAnchor="end" className="fill-faint font-mono text-[10.5px]">
              {fmt(t)}
            </text>
          </g>
        ))}
        {data.labels.map((label, i) => (
          <text key={i} x={L + band * i + band / 2} y={H - B + 18} textAnchor="middle" className="fill-ink text-[11.5px]">
            <title>{label}</title>
            {label.length > chars ? `${label.slice(0, chars - 1)}…` : label}
          </text>
        ))}
        {kind === "bar"
          ? data.series.map((s, si) => {
              const inner = band * 0.7;
              const bw = inner / data.series.length;
              const rest = si === 0 ? "#0a0a0a" : si === 1 ? `url(#hatch-${id})` : "#ffffff";
              return s.values.map((v, i) => {
                const x = L + band * i + (band - inner) / 2 + si * bw;
                const top = Math.min(y(v), zero);
                const h = Math.max(1, Math.abs(zero - y(v)));
                const key = `${si}-${i}`;
                const labelled = n * data.series.length <= 14;
                return (
                  <g key={key}>
                    <rect
                      data-bar
                      x={x + 1}
                      y={top}
                      width={Math.max(2, bw - 3)}
                      height={h}
                      rx={Math.min(5, bw / 4)}
                      fill={hover === key ? COLOURS[si % COLOURS.length] : rest}
                      stroke="#0a0a0a"
                      strokeWidth={2}
                      strokeDasharray={s.estimated[i] ? "5 3" : undefined}
                      className="cursor-pointer transition-[fill] duration-300"
                      onMouseEnter={() => show(key, x + bw / 2, top, data.labels[i], s, i)}
                      onMouseLeave={clear}
                    >
                      <title>{`${data.labels[i]}: ${s.estimated[i] ? "≈" : ""}${fmt(v)}`}</title>
                    </rect>
                    {labelled && (
                      <text data-value x={x + bw / 2} y={top - 6} textAnchor="middle" className="pointer-events-none fill-ink font-mono text-[10.5px] font-semibold">
                        {s.estimated[i] ? "≈" : ""}
                        {fmt(v)}
                      </text>
                    )}
                  </g>
                );
              });
            })
          : data.series.map((s, si) => {
              const pts = s.values.map((v, i) => [L + band * i + band / 2, y(v)] as const);
              return (
                <g key={si}>
                  <g clipPath={`url(#reveal-${id})`}>
                    <path
                      data-line
                      d={pts.map(([px, py], i) => `${i ? "L" : "M"} ${px} ${py}`).join(" ")}
                      fill="none"
                      stroke="#0a0a0a"
                      strokeWidth={2.5}
                      strokeLinejoin="round"
                      strokeDasharray={DASHES[si % DASHES.length] || undefined}
                    />
                  </g>
                  {pts.map(([px, py], i) => {
                    const key = `${si}-${i}`;
                    return (
                      <g key={i} onMouseEnter={() => show(key, px, py, data.labels[i], s, i)} onMouseLeave={clear} className="cursor-pointer">
                        <circle cx={px} cy={py} r={12} fill="transparent" />
                        <circle
                          data-point
                          cx={px}
                          cy={py}
                          r={hover === key ? 6.5 : 4.5}
                          fill={hover === key ? COLOURS[si % COLOURS.length] : si === 0 ? "#0a0a0a" : "#ffffff"}
                          stroke="#0a0a0a"
                          strokeWidth={2}
                          className="transition-[fill,r] duration-300"
                        >
                          <title>{`${data.labels[i]}: ${s.estimated[i] ? "≈" : ""}${fmt(s.values[i])}`}</title>
                        </circle>
                      </g>
                    );
                  })}
                </g>
              );
            })}
        <line x1={L} x2={W - R} y1={zero} y2={zero} stroke="#0a0a0a" strokeWidth={2} />
      </g>
    );
  }

  const legend =
    kind !== "pie" && (data.series.length > 1 || data.series[0].name) ? (
      <div className="flex flex-wrap items-center gap-x-4 gap-y-1">
        {data.series.map((s, si) => (
          <span key={si} className="flex items-center gap-1.5 font-mono text-[11px]">
            {kind === "bar" ? (
              <span
                className="inline-block h-3 w-3 rounded-[3px] border-2 border-ink"
                style={{
                  background:
                    si === 0
                      ? "#0a0a0a"
                      : si === 1
                        ? "repeating-linear-gradient(45deg,#0a0a0a 0 2px,#fff 2px 5px)"
                        : "#fff",
                }}
              />
            ) : (
              <svg width="22" height="8" aria-hidden>
                <line x1="1" x2="21" y1="4" y2="4" stroke="#0a0a0a" strokeWidth="2.5" strokeDasharray={DASHES[si % DASHES.length] || undefined} />
              </svg>
            )}
            {s.name}
          </span>
        ))}
      </div>
    ) : (
      <span />
    );

  const summary = `${kind} chart of ${data.series.map((s) => s.name).join(", ")} by ${data.labelHeader}`;

  return (
    <div ref={box} className="my-1">
      <div className="overflow-hidden rounded-xl border-2 border-ink bg-card">
        <div className="flex items-center justify-between gap-3 border-b-2 border-ink px-3 py-2">
          {asTable ? <span className="label">{data.labelHeader}</span> : legend}
          <button
            type="button"
            data-press="0"
            data-color="blue"
            onClick={() => setAsTable(!asTable)}
            className="label flex shrink-0 items-center gap-1.5 rounded-lg border-2 border-ink bg-card px-2 py-0.5"
            aria-pressed={asTable}
          >
            {asTable ? <BarChart3 size={13} strokeWidth={2.5} /> : <Table2 size={13} strokeWidth={2.5} />}
            {asTable ? "Chart" : "Table"}
          </button>
        </div>
        {asTable ? (
          <div className="p-2">{table}</div>
        ) : (
          <div className="relative px-1 pt-3 pb-1">
            <svg ref={svg} width={W} height={H} viewBox={`0 0 ${W} ${H}`} role="img" aria-label={summary} className="block max-w-full">
              {body}
            </svg>
            {tip && (
              <div
                className="pointer-events-none absolute z-10 -translate-x-1/2 -translate-y-[calc(100%+10px)] rounded-lg border-2 border-ink bg-card px-2 py-1 font-mono text-[11px] font-semibold whitespace-nowrap"
                style={{ left: tip.x + 4, top: tip.y + 12 }}
              >
                {tip.text}
              </div>
            )}
          </div>
        )}
        {!asTable && kind !== "pie" && (
          <p className="px-3 pb-2 font-mono text-[10.5px] text-faint">
            {data.labelHeader}
            {anyEstimate && " · ≈ / dashed: estimated from a chart in the document, not printed in it"}
          </p>
        )}
        {!asTable && kind === "pie" && anyEstimate && (
          <p className="px-3 pb-2 font-mono text-[10.5px] text-faint">≈: estimated from a chart in the document</p>
        )}
      </div>
      {chips && <p className="label mt-2 text-right text-faint">Source {chips}</p>}
    </div>
  );
}
