"use client";

/**
 * GSAP set-up shared by every component. Motion is decoration only: every animation
 * starts from (or ends at) the element's normal state, so skipping it changes nothing.
 * Readers who ask their OS for reduced motion get no animation at all.
 *
 * The brutalist motion language lives here too:
 * - `usePress()`: every `[data-press]` element lifts on hover (its hard shadow grows)
 *   and sinks into the page when pressed (the shadow goes to zero), then springs back.
 * - `stamp()`: a raised box lands on the page, its shadow settling to its resting depth.
 * - `drawIn()`: an icon's strokes draw themselves (DrawSVG).
 * - `scramble()`: text resolves out of block characters (ScrambleText).
 */
import { useGSAP } from "@gsap/react";
import gsap from "gsap";
import { DrawSVGPlugin } from "gsap/DrawSVGPlugin";
import { ScrambleTextPlugin } from "gsap/ScrambleTextPlugin";
import { SplitText } from "gsap/SplitText";
import { useEffect } from "react";

gsap.registerPlugin(useGSAP, SplitText, DrawSVGPlugin, ScrambleTextPlugin);
gsap.defaults({ ease: "expo.out", duration: 0.6 });

export const reducedMotion = () =>
  typeof window !== "undefined" && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

/** A hard shadow `d` px deep, written the way browsers report it so GSAP can tween it. */
export const shadow = (d: number) => `rgb(10, 10, 10) ${d}px ${d}px 0px 0px`;

/** Show `[data-intro]` elements (hidden by CSS until animated) without animating them. */
export function revealIntro(scope: Element | null) {
  if (scope) gsap.set(scope.querySelectorAll("[data-intro]"), { visibility: "visible" });
}

/** Run `out` (an exit animation) and then `done`; just `done` when motion is reduced. */
export function exit(target: gsap.TweenTarget, vars: gsap.TweenVars, done: () => void) {
  if (reducedMotion() || !target) return done();
  gsap.to(target, { duration: 0.25, ease: "power3.in", ...vars, onComplete: done });
}

/** A box with a `depth` px hard shadow drops onto the page and settles. */
export function stamp(target: gsap.TweenTarget, depth = 4, vars: gsap.TweenVars = {}) {
  if (reducedMotion() || !target) return;
  gsap.fromTo(
    target,
    { x: -10, y: -10, opacity: 0, boxShadow: shadow(depth + 10) },
    { x: 0, y: 0, opacity: 1, boxShadow: shadow(depth), duration: 0.7, ease: "expo.out", clearProps: "transform", ...vars },
  );
}

/** The strokes of the SVG icons inside `scope` draw themselves. */
export function drawIn(scope: Element | null | undefined, vars: gsap.TweenVars = {}) {
  if (!scope || reducedMotion()) return;
  const strokes = scope.querySelectorAll("path, line, polyline, circle, rect");
  if (strokes.length) gsap.from(strokes, { drawSVG: 0, duration: 0.8, stagger: 0.06, ease: "power2.inOut", ...vars });
}

/** Text resolves out of block characters into `text`. */
export function scramble(target: Element | null | undefined, text: string, duration = 0.8) {
  if (!target) return;
  if (reducedMotion()) {
    target.textContent = text;
    return;
  }
  gsap.to(target, { duration, ease: "none", scrambleText: { text, chars: "█▓▒░/\\#", speed: 0.6 } });
}

/**
 * Press physics for every `[data-press]` element, through one set of listeners on the
 * document. `data-press="4"` is the resting shadow depth in px (0 = flat until hovered).
 * Hover lifts it 2 px up and left with a deeper shadow; pressing sinks it to the page;
 * releasing springs it back. Disabled controls stay still.
 */
export function usePress() {
  useEffect(() => {
    if (reducedMotion()) return;
    const find = (t: EventTarget | null) => (t instanceof Element ? t.closest<HTMLElement>("[data-press]") : null);
    const usable = (el: HTMLElement | null): el is HTMLElement => !!el && !el.matches(":disabled, [aria-disabled='true']");
    const depth = (el: HTMLElement) => Number(el.dataset.press || 0);
    const to = (el: HTMLElement, vars: gsap.TweenVars) => {
      if (getComputedStyle(el).boxShadow === "none") gsap.set(el, { boxShadow: shadow(0) });
      gsap.to(el, { overwrite: "auto", ...vars });
    };
    const lift = (el: HTMLElement, ease = "power3.out") =>
      to(el, { x: -2, y: -2, boxShadow: shadow(depth(el) + 2), duration: 0.3, ease });
    const rest = (el: HTMLElement) => to(el, { x: 0, y: 0, boxShadow: shadow(depth(el)), duration: 0.35, ease: "power3.out" });

    const over = (e: PointerEvent) => {
      const el = find(e.target);
      if (usable(el) && !el.contains(e.relatedTarget as Node | null)) lift(el);
    };
    const out = (e: PointerEvent) => {
      const el = find(e.target);
      if (el && !el.contains(e.relatedTarget as Node | null)) rest(el);
    };
    const down = (e: PointerEvent) => {
      const el = find(e.target);
      if (!usable(el)) return;
      const d = Math.max(depth(el), 2);
      to(el, { x: d, y: d, boxShadow: shadow(0), duration: 0.08, ease: "power2.out" });
    };
    const up = (e: PointerEvent) => {
      const el = find(e.target);
      if (usable(el)) lift(el, "back.out(3)");
    };
    document.addEventListener("pointerover", over);
    document.addEventListener("pointerout", out);
    document.addEventListener("pointerdown", down);
    document.addEventListener("pointerup", up);
    return () => {
      document.removeEventListener("pointerover", over);
      document.removeEventListener("pointerout", out);
      document.removeEventListener("pointerdown", down);
      document.removeEventListener("pointerup", up);
    };
  }, []);
}

export { gsap, SplitText, useGSAP };
