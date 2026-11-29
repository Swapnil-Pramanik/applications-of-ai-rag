"use client";

import { useRef } from "react";

import { gsap, reducedMotion, revealIntro, SplitText, useGSAP } from "@/lib/motion";

/**
 * A welcome heading whose letters rise into place, followed by everything else marked
 * `data-intro` (the subtitle, the upload area). Anything marked `data-bob` then floats
 * gently. It plays again when the title changes.
 */
export default function Welcome({
  title,
  className,
  children,
}: {
  title: string;
  className?: string;
  children?: React.ReactNode;
}) {
  const root = useRef<HTMLDivElement>(null);

  useGSAP(
    () => {
      const el = root.current;
      if (!el) return;
      if (reducedMotion()) return revealIntro(el);
      const heading = el.querySelector("h1");
      const rest = el.querySelectorAll("[data-intro]:not(h1)");
      gsap.set(el.querySelectorAll("[data-intro]"), { visibility: "visible" });
      const split = heading ? SplitText.create(heading, { type: "words,chars", mask: "words" }) : null;
      const tl = gsap.timeline();
      if (split) {
        tl.from(split.chars, {
          yPercent: 115,
          rotate: 8,
          opacity: 0,
          duration: 0.8,
          ease: "power4.out",
          stagger: 0.02,
        });
      }
      tl.from(rest, { y: 18, opacity: 0, filter: "blur(6px)", duration: 0.7, stagger: 0.12 }, split ? "-=0.5" : 0);
      gsap.to(el.querySelectorAll("[data-bob]"), {
        y: -5,
        duration: 1.6,
        ease: "sine.inOut",
        repeat: -1,
        yoyo: true,
        delay: tl.duration(),
      });
      return () => split?.revert();
    },
    { scope: root, dependencies: [title], revertOnUpdate: true },
  );

  return (
    <div ref={root} className={className}>
      <h1 data-intro className="text-3xl font-semibold tracking-tight sm:text-4xl">
        {title}
      </h1>
      {children}
    </div>
  );
}
