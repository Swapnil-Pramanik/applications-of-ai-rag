"use client";

import { useRef } from "react";

import { gsap, reducedMotion, useGSAP } from "@/lib/motion";

/**
 * The backdrop behind the chat: graph paper and a few outlined shapes (a square, a
 * circle, a cross) that drift and turn slowly and lean away from the pointer.
 * Purely decorative and very faint, so it never competes with the answer.
 */
export default function Backdrop() {
  const root = useRef<HTMLDivElement>(null);

  useGSAP(
    () => {
      if (reducedMotion()) return;
      gsap.from(root.current, { opacity: 0, duration: 1.4, ease: "power1.out" });
      const shapes = gsap.utils.toArray<HTMLElement>("[data-shape]");
      shapes.forEach((shape, i) => {
        gsap.to(shape, { rotate: i % 2 ? -360 : 360, duration: 60 + i * 15, ease: "none", repeat: -1 });
        gsap.to(shape, { yPercent: 18, duration: 7 + i * 2, ease: "sine.inOut", repeat: -1, yoyo: true });
      });
      // Parallax: each shape leans away from the pointer by a different amount.
      const movers = shapes.map((shape, i) => ({
        x: gsap.quickTo(shape, "x", { duration: 1.2, ease: "power3.out" }),
        y: gsap.quickTo(shape, "y", { duration: 1.2, ease: "power3.out" }),
        k: 14 + i * 10,
      }));
      const onMove = (e: PointerEvent) => {
        const dx = e.clientX / window.innerWidth - 0.5;
        const dy = e.clientY / window.innerHeight - 0.5;
        movers.forEach((m) => {
          m.x(-dx * m.k);
          m.y(-dy * m.k);
        });
      };
      window.addEventListener("pointermove", onMove);
      return () => window.removeEventListener("pointermove", onMove);
    },
    { scope: root },
  );

  return (
    <div ref={root} aria-hidden className="pointer-events-none absolute inset-0 -z-10 overflow-hidden">
      <div className="grid-paper absolute inset-0" />
      <div data-shape className="absolute top-[14%] left-[7%] h-24 w-24 border-2 border-ink/10" />
      <div data-shape className="absolute top-[42%] right-[6%] h-40 w-40 rounded-full border-2 border-ink/10" />
      <div data-shape className="absolute bottom-[16%] left-[22%] h-16 w-16">
        <span className="absolute top-1/2 left-0 h-0.5 w-full -translate-y-1/2 bg-ink/10" />
        <span className="absolute top-0 left-1/2 h-full w-0.5 -translate-x-1/2 bg-ink/10" />
      </div>
    </div>
  );
}
