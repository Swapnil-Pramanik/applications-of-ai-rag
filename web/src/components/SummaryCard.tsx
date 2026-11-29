"use client";

import { ChevronDown } from "lucide-react";
import { useEffect, useRef, useState } from "react";

import type { Source } from "@/lib/api";
import { exit, gsap, reducedMotion, useGSAP } from "@/lib/motion";

const WIDE = "(min-width: 1280px)";

/**
 * Floating, rounded card in the top-right corner with the summary of each selected
 * source. Open by default on wide screens, folded to a small pill elsewhere so it
 * never covers the chat; the reader can fold or unfold it either way. It folds itself
 * away when the conversation starts (`fold`), so it does not sit over the answers.
 */
export default function SummaryCard({ sources, fold }: { sources: Source[]; fold: boolean }) {
  // null = not toggled yet: CSS decides (open from 1280px up), so server and client agree.
  const [open, setOpen] = useState<boolean | null>(null);
  const card = useRef<HTMLDivElement>(null);
  const body = useRef<HTMLDivElement>(null);
  const chevron = useRef<SVGSVGElement>(null);
  const visible = sources.length > 0;
  const summaries = sources.map((s) => s.summary ?? s.guide_status).join("|");

  // The card drops in from the corner the first time there is something to summarise.
  useGSAP(
    () => {
      if (!visible || reducedMotion()) return;
      gsap.from(card.current, {
        y: -18,
        x: 12,
        scale: 0.94,
        opacity: 0,
        duration: 0.8,
        ease: "back.out(1.8)",
        delay: 0.35,
        transformOrigin: "top right",
      });
    },
    { dependencies: [visible] },
  );

  // Unfolding: the body grows to its height and the summaries fade up one after another.
  useGSAP(
    () => {
      const isOpen = open ?? window.matchMedia(WIDE).matches;
      if (reducedMotion() || !body.current) {
        gsap.set(chevron.current, { rotate: isOpen ? 180 : 0 });
        return;
      }
      gsap.to(chevron.current, { rotate: isOpen ? 180 : 0, duration: 0.45, ease: "back.out(2)" });
      if (open !== true) return;
      gsap.fromTo(
        body.current,
        { height: 0, opacity: 0 },
        { height: "auto", opacity: 1, duration: 0.5, ease: "power3.out", clearProps: "height,opacity" },
      );
      gsap.from(body.current.querySelectorAll("[data-summary]"), { y: 10, opacity: 0, stagger: 0.08, duration: 0.4, delay: 0.12 });
    },
    { dependencies: [open, visible] },
  );

  // A summary that has just been written fades in.
  useGSAP(
    () => {
      if (reducedMotion() || !body.current) return;
      gsap.from(body.current.querySelectorAll("[data-summary-text]"), { opacity: 0, y: 4, duration: 0.6 });
    },
    { dependencies: [summaries] },
  );

  useEffect(() => {
    if (!fold || !body.current || getComputedStyle(body.current).display === "none") return;
    exit(body.current, { height: 0, opacity: 0, duration: 0.35 }, () => setOpen(false));
  }, [fold]);

  if (!visible) return null;

  const toggle = () => {
    const isOpen = open ?? window.matchMedia(WIDE).matches;
    if (isOpen) exit(body.current, { height: 0, opacity: 0, duration: 0.3 }, () => setOpen(false));
    else setOpen(true);
  };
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
      className={`absolute top-16 right-4 z-20 rounded-2xl border border-line bg-card/90 shadow-float backdrop-blur-md ${width}`}
    >
      <button
        type="button"
        onClick={toggle}
        className="flex w-full items-center justify-between gap-2 px-4 py-2.5 text-left"
        aria-expanded={open ?? undefined}
      >
        <span className="text-[11px] font-medium tracking-wider text-faint uppercase">
          Summary{sources.length > 1 ? ` · ${sources.length} sources` : ""}
        </span>
        <ChevronDown ref={chevron} size={15} className="text-faint" />
      </button>
      <div ref={body} className={`overflow-hidden ${shown}`}>
        <div className="max-h-[50vh] space-y-4 overflow-y-auto px-4 pb-4">
          {sources.map((s) => (
            <div key={s.filename} data-summary>
              {sources.length > 1 && <div className="truncate text-xs text-faint">{s.filename}</div>}
              <p data-summary-text className="mt-0.5 text-sm leading-relaxed">
                {s.summary ??
                  (s.guide_status === "pending" ? (
                    <span className="shimmer">Reading the document…</span>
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
