"use client";

import { Check, SlidersHorizontal } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";

import type { Meta } from "@/lib/api";
import { drawIn, exit, gsap, reducedMotion, scramble, stamp, useGSAP } from "@/lib/motion";

interface Props {
  meta: Meta | null;
  strategy: string;
  generate: boolean;
  compare: boolean;
  onStrategy: (key: string) => void;
  onGenerate: (on: boolean) => void;
  onCompare: (on: boolean) => void;
}

function Switch({ on, label, onChange }: { on: boolean; label: string; onChange: (on: boolean) => void }) {
  const knob = useRef<HTMLSpanElement>(null);
  const first = useRef(true);
  // The knob springs across, squashing a little on the way.
  useGSAP(
    () => {
      const x = on ? 20 : 0;
      if (first.current || reducedMotion()) {
        first.current = false;
        gsap.set(knob.current, { x });
        return;
      }
      gsap
        .timeline()
        .to(knob.current, { scaleX: 1.35, duration: 0.12, ease: "power2.out" })
        .to(knob.current, { x, duration: 0.45, ease: "back.out(2.5)" }, 0)
        .to(knob.current, { scaleX: 1, duration: 0.3, ease: "power2.out" }, 0.15);
    },
    { dependencies: [on] },
  );
  return (
    <button
      type="button"
      role="switch"
      aria-checked={on}
      aria-label={label}
      onClick={() => onChange(!on)}
      data-press="0"
      className={`relative h-6 w-11 shrink-0 border-2 border-ink transition-colors duration-300 ${on ? "bg-ink" : "bg-card"}`}
    >
      <span
        ref={knob}
        className={`absolute top-0.5 left-0.5 h-4 w-4 transition-colors duration-300 ${on ? "bg-card" : "bg-ink"}`}
      />
    </button>
  );
}

/** The adjustments button inside the composer, and the settings menu it opens above it. */
export default function SettingsMenu(props: Props) {
  const { meta, strategy, generate, compare } = props;
  const [open, setOpen] = useState(false);
  const root = useRef<HTMLDivElement>(null);
  const panel = useRef<HTMLDivElement>(null);
  const list = useRef<HTMLDivElement>(null);
  const highlight = useRef<HTMLDivElement>(null);
  const icon = useRef<SVGSVGElement>(null);
  const strategies = meta?.strategies ?? [];
  const current = strategies.find((s) => s.key === strategy);

  const label = useRef<HTMLSpanElement>(null);
  const shownLabel = compare ? "Compare all" : (current?.label ?? "Settings");

  const close = useCallback(() => {
    exit(panel.current, { opacity: 0, y: 12, duration: 0.2 }, () => setOpen(false));
  }, []);

  // The button's label resolves out of block characters when the strategy changes.
  const firstLabel = useRef(true);
  useGSAP(
    () => {
      if (firstLabel.current) {
        firstLabel.current = false;
        return;
      }
      scramble(label.current, shownLabel, 0.6);
    },
    { dependencies: [shownLabel] },
  );

  useEffect(() => {
    if (!open) return;
    const onDown = (e: MouseEvent) => {
      if (!root.current?.contains(e.target as Node)) close();
    };
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && close();
    window.addEventListener("mousedown", onDown);
    window.addEventListener("keydown", onKey);
    return () => {
      window.removeEventListener("mousedown", onDown);
      window.removeEventListener("keydown", onKey);
    };
  }, [open, close]);

  // The sliders icon turns as the menu opens; the menu grows out of the button.
  useGSAP(
    () => {
      if (reducedMotion()) return;
      gsap.to(icon.current, { rotate: open ? 180 : 0, duration: 0.6, ease: "expo.out" });
      if (!open) return;
      stamp(panel.current, 6);
      gsap.from(panel.current!.querySelectorAll("[data-item]"), { x: -14, opacity: 0, stagger: 0.04, duration: 0.5, delay: 0.1 });
    },
    { dependencies: [open] },
  );

  // A solid block slides to the chosen strategy and inverts it (mix-blend-mode:
  // difference turns the black text under it white); its tick draws itself.
  useGSAP(
    () => {
      if (!open || !list.current || !highlight.current) return;
      const chosen = list.current.querySelector<HTMLElement>('[aria-pressed="true"]');
      if (!chosen) return;
      const to = { y: chosen.offsetTop, height: chosen.offsetHeight, opacity: 1 };
      if (reducedMotion() || gsap.getProperty(highlight.current, "opacity") === 0) gsap.set(highlight.current, to);
      else gsap.to(highlight.current, { ...to, duration: 0.55, ease: "expo.inOut" });
      drawIn(chosen.querySelector("[data-check]"), { delay: 0.2, duration: 0.45 });
    },
    { dependencies: [open, strategy] },
  );

  return (
    <div ref={root} className="relative shrink-0">
      <button
        type="button"
        onClick={() => (open ? close() : setOpen(true))}
        data-press="0"
        className={`flex h-10 items-center gap-2 border-2 border-ink px-2.5 transition-colors ${
          open ? "bg-ink text-card" : "bg-card text-ink"
        }`}
        aria-label="Settings"
        aria-expanded={open}
        title={current ? `Settings · ${current.label}${compare ? " · comparing all three" : ""}` : "Settings"}
      >
        <SlidersHorizontal ref={icon} size={17} />
        <span ref={label} className="label hidden max-w-40 truncate sm:inline">
          {shownLabel}
        </span>
      </button>

      {open && (
        <div
          ref={panel}
          role="dialog"
          aria-label="Settings"
          className="brut-lg absolute right-0 bottom-full z-40 mb-4 w-[min(23rem,calc(100vw-2rem))] border-2 border-ink bg-card"
        >
          <p data-item className="label border-b-2 border-ink px-3 py-2">
            Retrieval strategy
          </p>
          <div ref={list} className="relative isolate bg-card">
            <div
              ref={highlight}
              aria-hidden
              className="pointer-events-none absolute inset-x-0 top-0 z-10 bg-white opacity-0 mix-blend-difference"
            />
            {strategies.map((s) => {
              const on = s.key === strategy;
              return (
                <button
                  key={s.key}
                  data-item
                  type="button"
                  onClick={() => props.onStrategy(s.key)}
                  className="relative flex w-full gap-3 border-b border-ink/20 px-3 py-2.5 text-left transition-colors last:border-0 hover:bg-surface"
                  aria-pressed={on}
                >
                  <span className="mt-0.5 grid h-4 w-4 shrink-0 place-items-center border-2 border-ink">
                    {on && <Check data-check size={12} strokeWidth={3.5} />}
                  </span>
                  <span className="min-w-0">
                    <span className="block text-sm font-bold uppercase">
                      {s.label} <span className="font-mono text-[11px] font-normal normal-case">· {s.family_label}</span>
                    </span>
                    <span className="block text-xs text-muted">{s.blurb}</span>
                  </span>
                </button>
              );
            })}
          </div>

          <div className="space-y-3 border-t-2 border-ink px-3 pt-3 pb-3">
            <div data-item className="flex items-center justify-between gap-3 text-sm">
              <span className="font-bold uppercase">
                Compare all three
                <span className="block text-xs font-normal normal-case text-muted">Answer with each strategy and compare their speed</span>
              </span>
              <Switch on={compare} label="Compare all three strategies" onChange={props.onCompare} />
            </div>
            <div data-item className="flex items-center justify-between gap-3 text-sm">
              <span className="font-bold uppercase">
                Write answers
                <span className="block text-xs font-normal normal-case text-muted">Off: show retrieved passages only, no API use</span>
              </span>
              <Switch on={generate} label="Write answers with the LLM" onChange={props.onGenerate} />
            </div>
            <p data-item className="label text-faint">
              Model · {meta?.llm ?? "…"}
            </p>
          </div>
        </div>
      )}
    </div>
  );
}
