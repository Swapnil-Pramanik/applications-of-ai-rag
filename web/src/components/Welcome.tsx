"use client";

import { useRef } from "react";

import { drawIn, gsap, reducedMotion, revealIntro, scramble, SplitText, useGSAP } from "@/lib/motion";

/**
 * A big welcome heading whose letters punch up into place (SplitText), a monospace
 * eyebrow that resolves out of block characters, then everything else marked
 * `data-intro` (the subtitle, the upload area). Icons marked `data-draw` draw their
 * strokes; anything marked `data-bob` then floats. It plays again when the title changes.
 */
export default function Welcome({
  title,
  eyebrow,
  className,
  children,
}: {
  title: string;
  eyebrow: string;
  className?: string;
  children?: React.ReactNode;
}) {
  const root = useRef<HTMLDivElement>(null);
  const eyebrowEl = useRef<HTMLParagraphElement>(null);

  useGSAP(
    () => {
      const el = root.current;
      if (!el) return;
      if (reducedMotion()) return revealIntro(el);
      const heading = el.querySelector("h1");
      const rest = el.querySelectorAll("[data-intro]:not(h1):not([data-eyebrow])");
      gsap.set(el.querySelectorAll("[data-intro]"), { visibility: "visible" });
      const split = heading ? SplitText.create(heading, { type: "words,chars", mask: "words" }) : null;
      const tl = gsap.timeline();
      tl.add(() => scramble(eyebrowEl.current, eyebrow, 0.7));
      if (split) tl.from(split.chars, { yPercent: 110, duration: 0.9, ease: "expo.out", stagger: 0.025 }, 0.1);
      tl.from(rest, { y: 24, opacity: 0, duration: 0.8, stagger: 0.1, ease: "expo.out" }, split ? "-=0.6" : 0);
      tl.add(() => el.querySelectorAll("[data-draw]").forEach((icon) => drawIn(icon)), "-=0.5");
      gsap.to(el.querySelectorAll("[data-bob]"), {
        y: -6,
        duration: 1.4,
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
      <p ref={eyebrowEl} data-intro data-eyebrow className="label mb-4 text-faint">
        {eyebrow}
      </p>
      <h1 data-intro className="text-4xl leading-[0.95] font-bold tracking-tight uppercase sm:text-6xl">
        {title}
      </h1>
      {children}
    </div>
  );
}
