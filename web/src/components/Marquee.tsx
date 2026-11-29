"use client";

import { useRef } from "react";

import { gsap, reducedMotion, useGSAP } from "@/lib/motion";

/**
 * A strip of words that scrolls endlessly (two copies of the list, moved by half its
 * width, so the loop has no seam). It slows to a crawl under the pointer.
 */
export default function Marquee({ items, className = "" }: { items: string[]; className?: string }) {
  const root = useRef<HTMLDivElement>(null);
  const track = useRef<HTMLDivElement>(null);
  const tween = useRef<gsap.core.Tween | null>(null);

  useGSAP(
    () => {
      if (reducedMotion()) return;
      tween.current = gsap.to(track.current, { xPercent: -50, duration: 30, ease: "none", repeat: -1 });
    },
    { scope: root },
  );
  const speed = (timeScale: number) => tween.current && gsap.to(tween.current, { timeScale, duration: 0.6, ease: "power2.out" });

  const copy = (hidden: boolean) => (
    <div className="flex shrink-0 items-center" aria-hidden={hidden || undefined}>
      {items.map((item) => (
        <span key={item} className="label flex items-center gap-6 pr-6 whitespace-nowrap">
          {item}
          <span aria-hidden>✱</span>
        </span>
      ))}
    </div>
  );

  return (
    <div
      ref={root}
      onMouseEnter={() => speed(0.15)}
      onMouseLeave={() => speed(1)}
      className={`overflow-hidden border-b-2 border-ink bg-card py-2 transition-colors duration-500 hover:bg-pop-yellow ${className}`}
    >
      <div ref={track} className="flex w-max">
        {copy(false)}
        {copy(true)}
      </div>
    </div>
  );
}
