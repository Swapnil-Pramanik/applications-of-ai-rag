"use client";

import { Check, SlidersHorizontal } from "lucide-react";
import { useEffect, useRef, useState } from "react";

import type { Meta } from "@/lib/api";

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

/** The adjustments button inside the composer, and the settings menu it opens above it. */
export default function SettingsMenu(props: Props) {
  const { meta, strategy, generate, compare } = props;
  const [open, setOpen] = useState(false);
  const root = useRef<HTMLDivElement>(null);
  const strategies = meta?.strategies ?? [];
  const current = strategies.find((s) => s.key === strategy);

  useEffect(() => {
    if (!open) return;
    const onDown = (e: MouseEvent) => {
      if (!root.current?.contains(e.target as Node)) setOpen(false);
    };
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && setOpen(false);
    window.addEventListener("mousedown", onDown);
    window.addEventListener("keydown", onKey);
    return () => {
      window.removeEventListener("mousedown", onDown);
      window.removeEventListener("keydown", onKey);
    };
  }, [open]);

  return (
    <div ref={root} className="relative shrink-0">
      <button
        type="button"
        onClick={() => setOpen(!open)}
        className={`flex h-9 items-center gap-1.5 rounded-full px-2.5 text-muted transition-colors hover:bg-line/60 hover:text-ink ${
          open ? "bg-line/60 text-ink" : ""
        }`}
        aria-label="Settings"
        aria-expanded={open}
        title={current ? `Settings · ${current.label}${compare ? " · comparing all three" : ""}` : "Settings"}
      >
        <SlidersHorizontal size={17} />
        <span className="hidden max-w-36 truncate text-xs sm:inline">
          {compare ? "Compare all" : (current?.label ?? "Settings")}
        </span>
      </button>

      {open && (
        <div
          role="dialog"
          aria-label="Settings"
          className="fade-up absolute right-0 bottom-full z-40 mb-3 w-[min(22rem,calc(100vw-2rem))] rounded-2xl border border-line bg-bg p-2 shadow-[0_8px_30px_rgba(0,0,0,0.12)]"
        >
          <p className="px-2 pt-1 pb-1.5 text-[11px] font-medium tracking-wider text-faint uppercase">
            Retrieval strategy
          </p>
          <div className="space-y-0.5">
            {strategies.map((s) => {
              const on = s.key === strategy;
              return (
                <button
                  key={s.key}
                  type="button"
                  onClick={() => props.onStrategy(s.key)}
                  className={`flex w-full gap-2.5 rounded-xl px-2 py-2 text-left transition-colors hover:bg-surface ${
                    on ? "bg-surface" : ""
                  }`}
                  aria-pressed={on}
                >
                  <span className="mt-0.5 grid h-4 w-4 shrink-0 place-items-center">
                    {on && <Check size={15} strokeWidth={2.5} />}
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
            <div className="flex items-center justify-between gap-3 text-sm">
              <span>
                Compare all three
                <span className="block text-xs text-muted">Answer with each strategy and compare their speed</span>
              </span>
              <Switch on={compare} label="Compare all three strategies" onChange={props.onCompare} />
            </div>
            <div className="flex items-center justify-between gap-3 text-sm">
              <span>
                Write answers
                <span className="block text-xs text-muted">Off: show retrieved passages only, no API use</span>
              </span>
              <Switch on={generate} label="Write answers with the LLM" onChange={props.onGenerate} />
            </div>
            <p className="text-xs text-faint">Model · {meta?.llm ?? "…"}</p>
          </div>
        </div>
      )}
    </div>
  );
}
