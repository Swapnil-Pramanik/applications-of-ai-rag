"use client";

import { useRef } from "react";

import { gsap, reducedMotion, useGSAP } from "@/lib/motion";

/**
 * A number that counts up to its value, keeping the value's own formatting: "160",
 * "0.63", "1.6 s". It counts from the previous value when the value changes (the
 * upload percentage), and from zero the first time. Text that is not a number is
 * shown as it is.
 */
export default function CountUp({ value, duration = 0.9, className }: { value: string; duration?: number; className?: string }) {
  const el = useRef<HTMLSpanElement>(null);
  const previous = useRef(0);

  useGSAP(
    () => {
      const match = /^(-?\d+(?:\.(\d+))?)([^]*)$/.exec(value);
      const node = el.current;
      if (!match || !node || reducedMotion()) return;
      const target = Number(match[1]);
      const decimals = match[2]?.length ?? 0;
      const rest = match[3];
      const counter = { n: previous.current };
      previous.current = target;
      gsap.to(counter, {
        n: target,
        duration,
        ease: "power2.out",
        onUpdate: () => {
          node.textContent = counter.n.toFixed(decimals) + rest;
        },
        onComplete: () => {
          node.textContent = value;
        },
      });
    },
    { dependencies: [value] },
  );

  return (
    <span ref={el} className={`tabular-nums ${className ?? ""}`}>
      {value}
    </span>
  );
}
