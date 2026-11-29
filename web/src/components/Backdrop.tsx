"use client";

import { useRef } from "react";

import { gsap, reducedMotion, useGSAP } from "@/lib/motion";

/**
 * The quiet light-mode backdrop behind the chat: a faint dot grid and three very soft
 * grey glows that drift slowly, so the white page never feels flat. Purely decorative.
 */
export default function Backdrop() {
  const root = useRef<HTMLDivElement>(null);

  useGSAP(
    () => {
      if (reducedMotion()) return;
      gsap.from(root.current, { opacity: 0, duration: 1.6, ease: "power1.out" });
      gsap.utils.toArray<HTMLElement>("[data-glow]").forEach((glow, i) => {
        const drift = () =>
          gsap.to(glow, {
            x: gsap.utils.random(-120, 120),
            y: gsap.utils.random(-80, 80),
            scale: gsap.utils.random(0.85, 1.25),
            duration: gsap.utils.random(9, 14),
            ease: "sine.inOut",
            delay: i * 0.6,
            onComplete: drift,
          });
        drift();
      });
    },
    { scope: root },
  );

  return (
    <div ref={root} aria-hidden className="pointer-events-none absolute inset-0 -z-10 overflow-hidden">
      <div className="dot-grid absolute inset-0" />
      <div data-glow className="absolute -top-24 left-[12%] h-80 w-80 rounded-full bg-zinc-200/45 blur-3xl" />
      <div data-glow className="absolute top-1/3 right-[8%] h-96 w-96 rounded-full bg-neutral-200/35 blur-3xl" />
      <div data-glow className="absolute bottom-0 left-1/3 h-72 w-72 rounded-full bg-zinc-300/20 blur-3xl" />
    </div>
  );
}
