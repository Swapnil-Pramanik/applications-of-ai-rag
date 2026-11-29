"use client";

import { Check, SlidersHorizontal } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";

import type { Meta } from "@/lib/api";
import { exit, gsap, reducedMotion, useGSAP } from "@/lib/motion";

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
      const x = on ? 16 : 0;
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
      className={`relative h-5 w-9 shrink-0 rounded-full transition-colors duration-300 ${on ? "bg-accent" : "bg-line"}`}
    >
      <span ref={knob} className="absolute top-0.5 left-0.5 h-4 w-4 rounded-full bg-card shadow-soft" />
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

  const close = useCallback(() => {
    exit(panel.current, { opacity: 0, y: 8, scale: 0.96, duration: 0.18 }, () => setOpen(false));
  }, []);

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
      gsap.to(icon.current, { rotate: open ? 180 : 0, duration: 0.5, ease: "back.out(2)" });
      if (!open) return;
      gsap
        .timeline()
        .from(panel.current, {
          opacity: 0,
          y: 14,
          scale: 0.92,
          transformOrigin: "bottom right",
          duration: 0.45,
          ease: "back.out(1.7)",
        })
        .from(panel.current!.querySelectorAll("[data-item]"), { y: 10, opacity: 0, stagger: 0.04, duration: 0.35 }, 0.08);
    },
    { dependencies: [open] },
  );

  // A soft pill slides behind the chosen strategy; the tick pops.
  useGSAP(
    () => {
      if (!open || !list.current || !highlight.current) return;
      const chosen = list.current.querySelector<HTMLElement>('[aria-pressed="true"]');
      if (!chosen) return;
      const to = { y: chosen.offsetTop, height: chosen.offsetHeight, opacity: 1 };
      if (reducedMotion() || gsap.getProperty(highlight.current, "opacity") === 0) gsap.set(highlight.current, to);
      else gsap.to(highlight.current, { ...to, duration: 0.45, ease: "power3.inOut" });
      if (!reducedMotion()) gsap.from(chosen.querySelector("[data-check]"), { scale: 0, rotate: -90, duration: 0.45, ease: "back.out(3)" });
    },
    { dependencies: [open, strategy] },
  );

  return (
    <div ref={root} className="relative shrink-0">
      <button
        type="button"
        onClick={() => (open ? close() : setOpen(true))}
        className={`flex h-9 items-center gap-1.5 rounded-full px-2.5 text-muted transition-colors hover:bg-surface hover:text-ink ${
          open ? "bg-surface text-ink" : ""
        }`}
        aria-label="Settings"
        aria-expanded={open}
        title={current ? `Settings · ${current.label}${compare ? " · comparing all three" : ""}` : "Settings"}
      >
        <SlidersHorizontal ref={icon} size={17} />
        <span className="hidden max-w-36 truncate text-xs sm:inline">
          {compare ? "Compare all" : (current?.label ?? "Settings")}
        </span>
      </button>

      {open && (
        <div
          ref={panel}
          role="dialog"
          aria-label="Settings"
          className="absolute right-0 bottom-full z-40 mb-3 w-[min(22rem,calc(100vw-2rem))] rounded-2xl border border-line bg-card p-2 shadow-float"
        >
          <p data-item className="px-2 pt-1 pb-1.5 text-[11px] font-medium tracking-wider text-faint uppercase">
            Retrieval strategy
          </p>
          <div ref={list} className="relative space-y-0.5">
            <div ref={highlight} aria-hidden className="absolute inset-x-0 top-0 rounded-xl bg-surface opacity-0" />
            {strategies.map((s) => {
              const on = s.key === strategy;
              return (
                <button
                  key={s.key}
                  data-item
                  type="button"
                  onClick={() => props.onStrategy(s.key)}
                  className="relative flex w-full gap-2.5 rounded-xl px-2 py-2 text-left transition-colors hover:bg-surface/60"
                  aria-pressed={on}
                >
                  <span className="mt-0.5 grid h-4 w-4 shrink-0 place-items-center">
                    {on && <Check data-check size={15} strokeWidth={2.5} />}
                  </span>
                  <span className="min-w-0">
                    <span className="block text-sm">
                      {s.label} <span className="text-xs text-faint">· {s.family_label}</span>
                    </span>
                    <span className="block text-xs text-muted">{s.blurb}</span>
                  </span>
                </button>
              );
            })}
          </div>

          <div className="mt-2 space-y-3 border-t border-line px-2 pt-3 pb-1.5">
            <div data-item className="flex items-center justify-between gap-3 text-sm">
              <span>
                Compare all three
                <span className="block text-xs text-muted">Answer with each strategy and compare their speed</span>
              </span>
              <Switch on={compare} label="Compare all three strategies" onChange={props.onCompare} />
            </div>
            <div data-item className="flex items-center justify-between gap-3 text-sm">
              <span>
                Write answers
                <span className="block text-xs text-muted">Off: show retrieved passages only, no API use</span>
              </span>
              <Switch on={generate} label="Write answers with the LLM" onChange={props.onGenerate} />
            </div>
            <p data-item className="text-xs text-faint">
              Model · {meta?.llm ?? "…"}
            </p>
          </div>
        </div>
      )}
    </div>
  );
}
