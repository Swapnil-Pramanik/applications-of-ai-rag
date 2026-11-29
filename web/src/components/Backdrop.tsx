"use client";

import { useRef } from "react";

import { gsap, reducedMotion, useGSAP } from "@/lib/motion";

/**
 * The backdrop behind the chat: faint graph paper that fades in on load.
 * Purely decorative, so it never competes with the answer.
 */
export default function Backdrop() {
  const root = useRef<HTMLDivElement>(null);

  useGSAP(
    () => {
      if (reducedMotion()) return;
      gsap.from(root.current, { opacity: 0, duration: 1.4, ease: "power1.out" });
    },
    { scope: root },
  );

  return (
    <div ref={root} aria-hidden className="pointer-events-none absolute inset-0 -z-10 overflow-hidden">
      <div className="grid-paper absolute inset-0" />
    </div>
  );
}
