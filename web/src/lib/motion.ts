"use client";

/**
 * GSAP set-up shared by every component. Motion is decoration only: every animation
 * starts from (or ends at) the element's normal state, so skipping it changes nothing.
 * Readers who ask their OS for reduced motion get no animation at all.
 *
 * The brutalist motion language lives here too:
 * - `usePress()`: every `[data-press]` element lifts on hover (a hard shadow appears),
 *   fills with its colour (`data-color`), sinks into the page when pressed, then springs
 *   back. Colour only ever appears while the reader interacts; at rest the page is
 *   black and white.
 * - `stamp()`: a raised box lands on the page, its shadow settling to its resting depth.
 * - `drawIn()`: an icon's strokes draw themselves (DrawSVG).
 * - `scramble()`: text resolves out of block characters (ScrambleText).
 */
import { useGSAP } from "@gsap/react";
import gsap from "gsap";
import { DrawSVGPlugin } from "gsap/DrawSVGPlugin";
import { Flip } from "gsap/Flip";
import { ScrambleTextPlugin } from "gsap/ScrambleTextPlugin";
import { SplitText } from "gsap/SplitText";
import { useEffect } from "react";

gsap.registerPlugin(useGSAP, SplitText, DrawSVGPlugin, ScrambleTextPlugin, Flip);
gsap.defaults({ ease: "expo.out", duration: 0.6 });

export const reducedMotion = () =>
  typeof window !== "undefined" && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

/**
 * Interaction colours (the same values as the `--pop-*` tokens in globals.css). Light
 * enough that black text and icons on them keep AA contrast.
 */
export const POP = {
  yellow: "#ffd84d",
  blue: "#8fb3ff",
  pink: "#ff9cc8",
  green: "#7ce3b1",
  orange: "#ffb36b",
} as const;
export type Pop = keyof typeof POP;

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

/**
 * A box drops onto the page and settles: it arrives lifted, with a short shadow, and the
 * shadow shrinks to its resting `depth` (0 for boxes that rest flat on the page).
 */
export function stamp(target: gsap.TweenTarget, depth = 0, vars: gsap.TweenVars = {}) {
  if (reducedMotion() || !target) return;
  gsap.fromTo(
    target,
    { x: -6, y: -6, opacity: 0, boxShadow: shadow(depth + 6) },
    {
      x: 0,
      y: 0,
      opacity: 1,
      boxShadow: shadow(depth),
      duration: 0.8,
      ease: "power3.out",
      clearProps: depth ? "transform" : "transform,boxShadow",
      ...vars,
    },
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
 * document. `data-press="0"` is the resting shadow depth in px (0 = flat until hovered);
 * `data-color` picks the fill from `POP` (yellow by default).
 * Hover lifts it 2 px up and left with a shadow and fills it with its colour; pressing
 * sinks it to the page; releasing springs it back; leaving fades the colour away and
 * hands the element back to its classes. Disabled controls stay still.
 */
export function usePress() {
  useEffect(() => {
    if (reducedMotion()) return;
    const find = (t: EventTarget | null) => (t instanceof Element ? t.closest<HTMLElement>("[data-press]") : null);
    const usable = (el: HTMLElement | null): el is HTMLElement => !!el && !el.matches(":disabled, [aria-disabled='true']");
    const depth = (el: HTMLElement) => Number(el.dataset.press || 0);
    const pop = (el: HTMLElement) => POP[(el.dataset.color as Pop) ?? "yellow"] ?? POP.yellow;
    // What the element's own classes say, ignoring the inline styles GSAP has set.
    const own = (el: HTMLElement) => {
      const saved = [el.style.backgroundColor, el.style.color, el.style.boxShadow];
      el.style.backgroundColor = el.style.color = el.style.boxShadow = "";
      const cs = getComputedStyle(el);
      const result = { backgroundColor: cs.backgroundColor, color: cs.color, none: cs.boxShadow === "none" };
      [el.style.backgroundColor, el.style.color, el.style.boxShadow] = saved;
      return result;
    };
    const to = (el: HTMLElement, vars: gsap.TweenVars) => {
      if (getComputedStyle(el).boxShadow === "none") gsap.set(el, { boxShadow: shadow(0) });
      gsap.to(el, { overwrite: "auto", ...vars });
    };
    const lift = (el: HTMLElement, ease = "power3.out") => {
      gsap.set(el, { transition: "none" }); // CSS colour transitions would fight the tween
      to(el, { x: -2, y: -2, boxShadow: shadow(depth(el) + 3), backgroundColor: pop(el), color: "#0a0a0a", duration: 0.3, ease });
    };
    const rest = (el: HTMLElement) => {
      const back = own(el);
      to(el, {
        x: 0,
        y: 0,
        boxShadow: shadow(depth(el)),
        backgroundColor: back.backgroundColor,
        color: back.color,
        duration: 0.4,
        ease: "power3.out",
        onComplete: () => void gsap.set(el, { clearProps: "backgroundColor,color,transition,boxShadow" }),
      });
    };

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
      to(el, { x: 1, y: 1, boxShadow: shadow(0), duration: 0.08, ease: "power2.out" });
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

export { Flip, gsap, SplitText, useGSAP };
