"use client";

import { ChevronDown } from "lucide-react";
import { useEffect, useLayoutEffect, useRef, useState } from "react";

import type { Source } from "@/lib/api";
import { Flip, gsap, reducedMotion, stamp, useGSAP } from "@/lib/motion";

const WIDE = "(min-width: 1280px)";

/**
 * Floating, rounded card in the top-right corner with the summary of each selected
 * source. Open by default on wide screens, folded to its header elsewhere so it never
 * covers the chat; the reader can fold or unfold it either way. It folds itself away
 * when the conversation starts (`fold`), so it does not sit over the answers.
 *
 * Folding and unfolding morph the card with GSAP Flip: its size and position are
 * recorded, the state changes, and the card eases from the old box to the new one, so
 * the width and height change together instead of jumping. The text fades out before
 * folding and back in after unfolding.
 */
export default function SummaryCard({ sources, fold }: { sources: Source[]; fold: boolean }) {
  // null = not toggled yet: CSS decides (open from 1280px up), so server and client agree.
  const [open, setOpen] = useState<boolean | null>(null);
  const card = useRef<HTMLDivElement>(null);
  const body = useRef<HTMLDivElement>(null);
  const chevron = useRef<SVGSVGElement>(null);
  const flip = useRef<Flip.FlipState | null>(null);
  const visible = sources.length > 0;
  const summaries = sources.map((s) => s.summary ?? s.guide_status).join("|");

  const isOpen = () => open ?? window.matchMedia(WIDE).matches;

  // Record the card's box, then change state; the layout effect animates from that box.
  const change = (next: boolean) => {
    if (!reducedMotion() && card.current) flip.current = Flip.getState(card.current);
    setOpen(next);
  };
  const fadeThen = (done: () => void) => {
    if (reducedMotion() || !body.current) return done();
    gsap.to(body.current, { opacity: 0, duration: 0.18, ease: "power2.in", onComplete: done });
  };
  const toggle = () => (isOpen() ? fadeThen(() => change(false)) : change(true));

  // The card lands in the corner the first time there is something to summarise.
  useGSAP(
    () => {
      if (visible) stamp(card.current, 4, { delay: 0.5 });
    },
    { dependencies: [visible] },
  );

  useLayoutEffect(() => {
    if (!visible) return;
    const opened = open ?? window.matchMedia(WIDE).matches;
    const state = flip.current;
    flip.current = null;
    if (reducedMotion() || !state) {
      gsap.set(chevron.current, { rotate: opened ? 180 : 0 });
      if (body.current) gsap.set(body.current, { clearProps: "opacity" });
      return;
    }
    gsap.to(chevron.current, { rotate: opened ? 180 : 0, duration: 0.55, ease: "power3.inOut" });
    Flip.from(state, { targets: card.current, duration: 0.55, ease: "power3.inOut" });
    if (opened && body.current) {
      gsap.fromTo(body.current, { opacity: 0 }, { opacity: 1, duration: 0.35, delay: 0.3, ease: "power2.out", clearProps: "opacity" });
      gsap.from(body.current.querySelectorAll("[data-summary]"), { y: 8, opacity: 0, stagger: 0.06, duration: 0.5, delay: 0.32, ease: "power3.out" });
    }
  }, [open, visible]);

  // A summary that has just been written fades in.
  useGSAP(
    () => {
      if (reducedMotion() || !body.current) return;
      gsap.from(body.current.querySelectorAll("[data-summary-text]"), { opacity: 0, y: 4, duration: 0.6 });
    },
    { dependencies: [summaries] },
  );

  // Fold away when the conversation starts.
  useEffect(() => {
    if (!fold || !body.current || getComputedStyle(body.current).display === "none") return;
    fadeThen(() => change(false));
  }, [fold]);

  if (!visible) return null;

  const shown = open === null ? "hidden xl:block" : open ? "block" : "hidden";
  // Folded, the card is only as wide as its label, so it stays clear of the chat.
  // Whole class names, so Tailwind can find them in the source.
  const width =
    open === null
      ? "w-auto xl:w-[min(20rem,calc(100%-2rem))]"
      : open
        ? "w-[min(20rem,calc(100%-2rem))]"
        : "w-auto";

  return (
    <div
      ref={card}
      className={`brut absolute top-28 right-4 z-20 overflow-hidden rounded-2xl border-2 border-ink bg-card ${width}`}
    >
      <button
        type="button"
        onClick={toggle}
        className="flex w-full items-center justify-between gap-3 px-4 py-2.5 text-left transition-colors duration-300 hover:bg-pop-yellow"
        aria-expanded={open ?? undefined}
      >
        <span className="label whitespace-nowrap">
          Summary{sources.length > 1 ? ` · ${sources.length} sources` : ""}
        </span>
        <ChevronDown ref={chevron} size={16} strokeWidth={2.5} />
      </button>
      <div ref={body} className={shown}>
        <div className="max-h-[50vh] space-y-4 overflow-y-auto border-t-2 border-ink px-4 pt-3 pb-4">
          {sources.map((s) => (
            <div key={s.filename} data-summary>
              {sources.length > 1 && <div className="truncate font-mono text-[11px] font-semibold">{s.filename}</div>}
              <p data-summary-text className="mt-0.5 text-sm leading-relaxed">
                {s.summary ??
                  (s.guide_status === "pending" ? (
                    <span className="font-mono text-xs text-muted">
                      Reading the document<span className="blink">_</span>
                    </span>
                  ) : (
                    <span className="text-muted">No summary (the LLM was unavailable).</span>
                  ))}
              </p>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
