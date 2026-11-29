"use client";

/**
 * GSAP set-up shared by every component. Motion is decoration only: every animation
 * starts from (or ends at) the element's normal state, so skipping it changes nothing.
 * Readers who ask their OS for reduced motion get no animation at all.
 */
import { useGSAP } from "@gsap/react";
import gsap from "gsap";
import { SplitText } from "gsap/SplitText";

gsap.registerPlugin(useGSAP, SplitText);
gsap.defaults({ ease: "power3.out", duration: 0.6 });

export const reducedMotion = () =>
  typeof window !== "undefined" && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

/** Show `[data-intro]` elements (hidden by CSS until animated) without animating them. */
export function revealIntro(scope: Element | null) {
  if (scope) gsap.set(scope.querySelectorAll("[data-intro]"), { visibility: "visible" });
}

/** Run `out` (an exit animation) and then `done`; just `done` when motion is reduced. */
export function exit(target: gsap.TweenTarget, vars: gsap.TweenVars, done: () => void) {
  if (reducedMotion() || !target) return done();
  gsap.to(target, { duration: 0.25, ease: "power2.in", ...vars, onComplete: done });
}

export { gsap, SplitText, useGSAP };
