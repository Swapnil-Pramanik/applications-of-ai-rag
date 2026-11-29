"use client";

import { X } from "lucide-react";
import { useEffect, useLayoutEffect, useRef, useState } from "react";

import type { Citation } from "@/lib/api";
import { gsap, reducedMotion, shadow, useGSAP } from "@/lib/motion";

const WIDTH = 340;
const GAP = 8;
const EDGE = 12;

/**
 * The quoted passage for one citation, as a bubble next to the number that was
 * clicked. Opens below the number (above it when there is no room), stays inside
 * the window, and closes on Escape, an outside click, or scrolling.
 */
export default function CitationBubble({
  citation,
  anchor,
  onClose,
}: {
  citation: Citation;
  anchor: HTMLElement;
  onClose: () => void;
}) {
  const bubble = useRef<HTMLDivElement>(null);
  const [place, setPlace] = useState<{
    left: number;
    top: number;
    arrow: number;
    above: boolean;
  } | null>(null);

  useLayoutEffect(() => {
    const a = anchor.getBoundingClientRect();
    const height = bubble.current?.offsetHeight ?? 160;
    const width = Math.min(WIDTH, window.innerWidth - 2 * EDGE);
    const centre = a.left + a.width / 2;
    const left = Math.min(
      Math.max(centre - width / 2, EDGE),
      window.innerWidth - width - EDGE,
    );
    const above =
      a.bottom + GAP + height > window.innerHeight - EDGE &&
      a.top - GAP - height > EDGE;
    setPlace({
      left,
      top: above ? a.top - GAP - height : a.bottom + GAP,
      arrow: centre - left,
      above,
    });
  }, [anchor, citation]);

  // Once placed, the bubble grows out of the number it belongs to.
  useGSAP(
    () => {
      if (!place || reducedMotion()) return;
      gsap.from(bubble.current, {
        opacity: 0,
        scale: 0.6,
        boxShadow: shadow(0),
        transformOrigin: `${place.arrow}px ${place.above ? "100%" : "0%"}`,
        duration: 0.55,
        ease: "expo.out",
      });
      gsap.from(bubble.current!.querySelectorAll("p, blockquote"), { x: -10, opacity: 0, stagger: 0.06, duration: 0.45, delay: 0.1 });
    },
    { dependencies: [place?.left, place?.top] },
  );

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    const onDown = (e: MouseEvent) => {
      const target = e.target as Node;
      if (!bubble.current?.contains(target) && !anchor.contains(target))
        onClose();
    };
    window.addEventListener("keydown", onKey);
    window.addEventListener("mousedown", onDown);
    window.addEventListener("scroll", onClose, true);
    window.addEventListener("resize", onClose);
    return () => {
      window.removeEventListener("keydown", onKey);
      window.removeEventListener("mousedown", onDown);
      window.removeEventListener("scroll", onClose, true);
      window.removeEventListener("resize", onClose);
    };
  }, [anchor, onClose]);

  return (
    <div
      ref={bubble}
      role="dialog"
      aria-label={`Source ${citation.number}`}
      className="brut fixed z-50 rounded-2xl border-2 border-ink bg-card px-4 py-3"
      style={{
        width: Math.min(
          WIDTH,
          typeof window === "undefined" ? WIDTH : window.innerWidth - 2 * EDGE,
        ),
        left: place?.left ?? -9999,
        top: place?.top ?? -9999,
        visibility: place ? "visible" : "hidden",
      }}
    >
      {place && (
        <span
          aria-hidden
          className={`absolute h-3 w-3 rotate-45 border-ink bg-card ${
            place.above
              ? "-bottom-[8px] border-r-2 border-b-2"
              : "-top-[8px] border-t-2 border-l-2"
          }`}
          style={{ left: Math.min(Math.max(place.arrow - 5, 14), WIDTH - 24) }}
        />
      )}
      <div className="flex items-start gap-2">
        <p className="min-w-0 flex-1 text-xs text-muted">
          <span className="mr-1 rounded bg-pop-pink px-1 font-mono font-bold text-ink">{citation.number}</span>{" "}
          {citation.title}
          <span className="font-mono text-faint"> · p. {citation.page_number}</span>
        </p>
        <button
          type="button"
          onClick={onClose}
          data-press="0"
          data-color="pink"
          className="-mt-0.5 -mr-1 grid h-6 w-6 place-items-center rounded-md border-2 border-ink bg-card"
          aria-label="Close source"
        >
          <X size={12} strokeWidth={3} />
        </button>
      </div>
      <blockquote className="mt-2.5 max-h-56 overflow-y-auto rounded-sm border-l-4 border-pop-pink pl-3 text-sm leading-relaxed whitespace-pre-line">
        {citation.quote}
      </blockquote>
    </div>
  );
}
