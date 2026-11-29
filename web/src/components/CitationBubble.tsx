"use client";

import { X } from "lucide-react";
import { useEffect, useLayoutEffect, useRef, useState } from "react";

import type { Citation } from "@/lib/api";
import { gsap, reducedMotion, useGSAP } from "@/lib/motion";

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
        scale: 0.9,
        y: place.above ? 8 : -8,
        transformOrigin: `${place.arrow}px ${place.above ? "100%" : "0%"}`,
        duration: 0.4,
        ease: "back.out(2)",
      });
      gsap.from(bubble.current!.querySelectorAll("p, blockquote"), { y: 6, opacity: 0, stagger: 0.06, duration: 0.35, delay: 0.08 });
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
      className="fixed z-50 rounded-2xl border border-line bg-card px-4 py-3 shadow-float"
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
          className={`absolute h-2.5 w-2.5 rotate-45 border-line bg-card ${
            place.above
              ? "-bottom-[6px] border-r border-b"
              : "-top-[6px] border-t border-l"
          }`}
          style={{ left: Math.min(Math.max(place.arrow - 5, 14), WIDTH - 24) }}
        />
      )}
      <div className="flex items-start gap-2">
        <p className="min-w-0 flex-1 text-xs text-muted">
          <span className="font-semibold text-ink">[{citation.number}]</span>{" "}
          {citation.title}
          <span className="text-faint"> · page {citation.page_number}</span>
        </p>
        <button
          type="button"
          onClick={onClose}
          className="-mt-0.5 -mr-1 rounded p-0.5 text-faint hover:text-ink"
          aria-label="Close source"
        >
          <X size={13} />
        </button>
      </div>
      <blockquote className="mt-1.5 max-h-56 overflow-y-auto text-sm leading-relaxed whitespace-pre-line">
        {citation.quote}
      </blockquote>
    </div>
  );
}
