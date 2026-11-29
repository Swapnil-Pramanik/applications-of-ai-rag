"use client";

import { ArrowUp, PanelLeft, SquarePen, Upload } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";

import Backdrop from "@/components/Backdrop";
import Marquee from "@/components/Marquee";
import ChatTurn, { type Turn } from "@/components/ChatTurn";
import SettingsMenu from "@/components/SettingsMenu";
import SourcesPanel from "@/components/SourcesPanel";
import SummaryCard from "@/components/SummaryCard";
import UploadProgress, { type Upload as UploadState } from "@/components/UploadProgress";
import Welcome from "@/components/Welcome";
import {
  addSource,
  ask,
  getMeta,
  getSources,
  removeSource,
  type Exchange,
  type Meta,
  type Source,
} from "@/lib/api";
import { exit, gsap, reducedMotion, revealIntro, shadow, usePress, useGSAP } from "@/lib/motion";

const ACCEPT = ".pdf,.docx,.txt,.md,.png,.jpg,.jpeg";
const DESKTOP = "(min-width: 1024px)";
const TICKER = [
  "Answers only from your documents",
  "Uninformed · BM25",
  "Informed · dense",
  "Informed + reranked · hybrid",
  "Every claim cited",
  "Whole-document second pass",
  "Arithmetic by a calculator, not the model",
];

/**
 * A side column. `open === null` means "not toggled yet": open on desktop, closed on
 * phones, decided by CSS so the server render and the first client render agree.
 * On desktop it is a real column that pushes the chat; on phones it slides over it.
 */
function SidePanel({
  title,
  open,
  onToggle,
  children,
}: {
  title: string;
  open: boolean | null;
  onToggle: () => void;
  children: React.ReactNode;
}) {
  const state =
    open === null
      ? "-translate-x-full lg:translate-x-0 lg:w-72"
      : open
        ? "translate-x-0 lg:w-72"
        : "-translate-x-full lg:translate-x-0 lg:w-0 lg:border-transparent";
  return (
    <aside
      aria-label={title}
      className={`fixed top-0 bottom-0 left-0 z-30 w-72 overflow-hidden border-r-2 border-ink bg-card transition-all duration-500 ease-[cubic-bezier(0.16,1,0.3,1)] lg:relative lg:z-auto lg:shrink-0 ${state}`}
    >
      <div data-intro data-intro-side className="flex h-full w-72 flex-col">
        <div className="flex h-14 shrink-0 items-center justify-between border-b-2 border-ink px-4">
          <h2 className="label">{title}</h2>
          <button
            type="button"
            data-press="0"
            onClick={onToggle}
            className="grid h-8 w-8 place-items-center rounded-lg border-2 border-ink bg-card"
            aria-label={`Collapse ${title}`}
            title={`Collapse ${title}`}
          >
            <PanelLeft size={17} />
          </button>
        </div>
        <div className="min-h-0 flex-1 overflow-y-auto px-4 pt-4 pb-6">{children}</div>
      </div>
    </aside>
  );
}

export default function Notebook() {
  const [meta, setMeta] = useState<Meta | null>(null);
  const [sources, setSources] = useState<Source[]>([]);
  const [selected, setSelected] = useState<Set<string>>(new Set());
  const [loadError, setLoadError] = useState<string | null>(null);
  const [upload, setUpload] = useState<UploadState | null>(null);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [strategy, setStrategy] = useState("hybrid+rerank");
  const [generate, setGenerate] = useState(true);
  const [compare, setCompare] = useState(false);
  const [turns, setTurns] = useState<Turn[]>([]);
  const [question, setQuestion] = useState("");
  const [sourcesOpen, setSourcesOpen] = useState<boolean | null>(null);
  const [dragging, setDragging] = useState(false);
  const nextId = useRef(1);
  const scroller = useRef<HTMLDivElement>(null);
  const fileInput = useRef<HTMLInputElement>(null);
  const textarea = useRef<HTMLTextAreaElement>(null);
  const root = useRef<HTMLDivElement>(null);
  const sendButton = useRef<HTMLButtonElement>(null);
  const conversation = useRef<HTMLDivElement>(null);
  const dropzone = useRef<HTMLButtonElement>(null);

  // First load: the Sources column slides in, the header drops, the message box rises.
  useGSAP(
    () => {
      if (reducedMotion()) return revealIntro(root.current);
      gsap.set("[data-intro-side], [data-intro-head], [data-intro-composer]", { visibility: "visible" });
      gsap
        .timeline({ defaults: { ease: "expo.out" } })
        .from("[data-intro-side]", { xPercent: -100, duration: 0.9 })
        .from("[data-intro-head] > *", { y: -40, opacity: 0, duration: 0.7, stagger: 0.08 }, 0.1)
        .from("[data-intro-composer]", { y: 60, opacity: 0, duration: 0.9 }, 0.2)
        // The message box lands: it starts flat on the page and its hard shadow rises.
        .from("[data-composer-form]", { x: 4, y: 4, boxShadow: shadow(0), duration: 0.7, ease: "back.out(2)" }, 0.75);
    },
    { scope: root },
  );

  usePress();

  // The drop area leans in while a file is dragged over the page.
  useGSAP(
    () => {
      if (!dropzone.current || reducedMotion()) return;
      gsap.to(dropzone.current, {
        scale: dragging ? 1.03 : 1,
        rotate: dragging ? -1 : 0,
        duration: 0.45,
        ease: dragging ? "back.out(2.5)" : "power3.out",
      });
    },
    { dependencies: [dragging] },
  );

  // Focus lifts the message box off the page and its shadow turns blue; blur sets it
  // back down in black and white.
  function focusComposer(on: boolean) {
    if (reducedMotion()) return;
    gsap.to("[data-composer-form]", {
      x: on ? -2 : 0,
      y: on ? -2 : 0,
      boxShadow: on ? shadow(7).replace("rgb(10, 10, 10)", "rgb(143, 179, 255)") : shadow(4),
      duration: 0.5,
      ease: on ? "expo.out" : "power3.out",
    });
  }

  function animateSend() {
    const button = sendButton.current;
    const arrow = button?.querySelector("svg");
    if (!button || !arrow || reducedMotion()) return;
    gsap
      .timeline()
      .to(arrow, { y: -26, duration: 0.2, ease: "power3.in" })
      .set(arrow, { y: 26 })
      .to(arrow, { y: 0, duration: 0.5, ease: "expo.out" });
  }

  // Initial load: the API's in-memory notebook may already hold sources.
  useEffect(() => {
    Promise.all([getMeta(), getSources()]).then(
      ([m, s]) => {
        setMeta(m);
        setSources(s);
        setSelected(new Set(s.map((x) => x.filename)));
      },
      (e: Error) => setLoadError(e.message),
    );
  }, []);

  // Guides are written in the background; poll until none is pending.
  const pending = sources.some((s) => s.guide_status === "pending");
  useEffect(() => {
    if (!pending) return;
    const timer = setInterval(() => {
      getSources().then(setSources, () => undefined);
    }, 2000);
    return () => clearInterval(timer);
  }, [pending]);

  // Follow the conversation while it grows, unless the reader has scrolled up.
  const followBottom = useCallback(() => {
    const el = scroller.current;
    if (el && el.scrollHeight - el.scrollTop - el.clientHeight < 160) el.scrollTop = el.scrollHeight;
  }, []);

  const busy = turns.some((t) => !t.result && !t.error);
  const selectedSources = sources.filter((s) => selected.has(s.filename));
  const canAsk = selectedSources.length > 0 && !busy;

  // From the "not toggled yet" state, flip whatever the screen size currently shows.
  const toggle = (open: boolean | null, set: (v: boolean) => void) => () =>
    set(open === null ? !window.matchMedia(DESKTOP).matches : !open);

  async function onAdd(file: File) {
    if (upload) return;
    setUpload({ filename: file.name, size: file.size, bytes: 0, server: null });
    setUploadError(null);
    try {
      const added = await addSource(
        file,
        (bytes) => setUpload((u) => (u ? { ...u, bytes } : u)),
        (server) => setUpload((u) => (u ? { ...u, server } : u)),
      );
      setSources((prev) => [...prev, added]);
      setSelected((prev) => new Set(prev).add(added.filename));
    } catch (e) {
      setUploadError((e as Error).message);
    } finally {
      setUpload(null);
    }
  }

  async function onRemove(filename: string) {
    try {
      await removeSource(filename);
      setSources((prev) => prev.filter((s) => s.filename !== filename));
      setSelected((prev) => {
        const next = new Set(prev);
        next.delete(filename);
        return next;
      });
    } catch (e) {
      setUploadError((e as Error).message);
    }
  }

  function toggleSource(filename: string) {
    setSelected((prev) => {
      const next = new Set(prev);
      if (next.has(filename)) next.delete(filename);
      else next.add(filename);
      return next;
    });
  }

  async function run(text: string) {
    const q = text.trim();
    if (!q || !canAsk) return;
    animateSend();
    const id = nextId.current++;
    const names = selectedSources.map((s) => s.filename);
    const strategies = meta?.strategies ?? [];
    // The last few answered turns, so follow-ups ("so what percentage is that?") make sense.
    const history: Exchange[] = turns
      .filter((t) => t.result && t.result.status !== "error" && t.result.status !== "retrieval_only")
      .slice(-3)
      .map((t) => ({
        question: t.result!.standalone_question || t.question,
        answer:
          t.result!.claims
          .filter((c) => c.kind !== "heading")
          .map((c) => c.text)
          .join(" ") ||
          `The document does not say this. ${t.result!.missing ?? ""}`.trim(),
      }));
    const strategyLabel = strategies.find((s) => s.key === strategy)?.label ?? strategy;
    setQuestion("");
    if (textarea.current) textarea.current.style.height = "";
    setTurns((prev) => [
      ...prev,
      { id, question: q, strategy, strategyLabel, generate, compare, sourceCount: names.length },
    ]);
    requestAnimationFrame(() => {
      if (scroller.current) scroller.current.scrollTop = scroller.current.scrollHeight;
    });
    const update = (patch: Partial<Turn>) =>
      setTurns((prev) => prev.map((t) => (t.id === id ? { ...t, ...patch } : t)));
    try {
      if (!compare) {
        update({ result: await ask(q, strategy, generate, names, history) });
        return;
      }
      // One after another rather than in parallel, so the timings do not compete
      // for the CPU or the LLM's rate limit. The chosen strategy's answer is shown.
      const comparison = [];
      for (const s of strategies) comparison.push(await ask(q, s.key, generate, names, history));
      const result = comparison.find((r) => r.strategy === strategy) ?? comparison[0];
      update({ result, comparison });
    } catch (e) {
      update({ error: (e as Error).message });
    }
  }

  const lastId = turns.at(-1)?.id;

  return (
    <div
      ref={root}
      className="flex h-full"
      onDragOver={(e) => {
        e.preventDefault();
        setDragging(true);
      }}
      onDragLeave={(e) => {
        if (e.currentTarget === e.target) setDragging(false);
      }}
      onDrop={(e) => {
        e.preventDefault();
        setDragging(false);
        const file = e.dataTransfer.files?.[0];
        if (file) onAdd(file);
      }}
    >
      <input
        ref={fileInput}
        type="file"
        accept={ACCEPT}
        className="hidden"
        onChange={(e) => {
          const file = e.target.files?.[0];
          if (file) onAdd(file);
          e.target.value = "";
        }}
      />

      <SidePanel title="Sources" open={sourcesOpen} onToggle={toggle(sourcesOpen, setSourcesOpen)}>
        <SourcesPanel
          sources={sources}
          selected={selected}
          upload={upload}
          uploadError={uploadError}
          onToggle={toggleSource}
          onToggleAll={() =>
            setSelected(
              sources.every((s) => selected.has(s.filename)) ? new Set() : new Set(sources.map((s) => s.filename)),
            )
          }
          onPick={() => fileInput.current?.click()}
          onRemove={onRemove}
        />
      </SidePanel>

      <div className="relative isolate flex min-w-0 flex-1 flex-col">
        <Backdrop />
        <SummaryCard sources={selectedSources} fold={turns.length > 0} />
        <header
          data-intro
          data-intro-head
          className="flex h-14 shrink-0 items-center justify-between border-b-2 border-ink bg-card px-3"
        >
          <div className="flex items-center gap-2">
            <button
              type="button"
              data-press="0"
              onClick={toggle(sourcesOpen, setSourcesOpen)}
              className={`grid h-9 w-9 place-items-center rounded-lg border-2 border-ink bg-card ${sourcesOpen === null ? "lg:hidden" : sourcesOpen ? "hidden" : ""}`}
              aria-label="Show sources"
              title="Show sources"
            >
              <PanelLeft size={17} />
            </button>
            <span className="flex items-center gap-2.5 px-1 text-[15px] font-bold tracking-tight uppercase">
              <span className="grid h-7 w-7 place-items-center rounded-lg bg-ink text-[14px] text-card">G</span>
              Grounded Notebook
            </span>
          </div>
          <div className="flex items-center gap-2">
            {turns.length > 0 && (
              <button
                type="button"
                data-press="0"
                data-color="pink"
                onClick={() => exit(conversation.current, { opacity: 0, x: 40, duration: 0.35 }, () => setTurns([]))}
                className="flex h-9 items-center gap-2 rounded-lg border-2 border-ink bg-card px-3"
                aria-label="New chat"
                title="New chat"
              >
                <SquarePen size={15} />
                <span className="label hidden sm:inline">New chat</span>
              </button>
            )}
          </div>
        </header>

        <main ref={scroller} className="min-h-0 flex-1 overflow-y-auto">
          {turns.length === 0 && <Marquee items={TICKER} />}
          <div className="mx-auto max-w-3xl px-5 pt-6 pb-10">
            {loadError && <p className="mb-8 rounded-xl border-2 border-ink bg-card px-3 py-2 font-mono text-sm">{loadError}</p>}

            {sources.length === 0 ? (
              <Welcome key="empty" eyebrow="[01] Add a source" title="Ask your documents" className="pt-10 sm:pt-16">
                <p data-intro className="mt-5 max-w-lg text-[16px] leading-relaxed text-muted">
                  Add files and ask. Pick an uninformed, informed or reranked retrieval strategy and compare how fast
                  each one gets to the answer. Every answer comes from your files, with citations.
                </p>
                <div data-intro className="mt-10 w-full max-w-lg">
                  {upload ? (
                    <UploadProgress upload={upload} />
                  ) : (
                    <button
                      ref={dropzone}
                      type="button"
                      data-press="0"
                      data-color="green"
                      onClick={() => fileInput.current?.click()}
                      className={`flex w-full flex-col items-center gap-3 rounded-2xl border-2 border-dashed border-ink px-6 py-12 transition-colors duration-300 ${
                        dragging ? "bg-pop-blue" : "bg-card"
                      }`}
                    >
                      <span data-bob data-draw className="grid h-12 w-12 place-items-center rounded-xl border-2 border-ink bg-card">
                        <Upload size={20} strokeWidth={2.25} />
                      </span>
                      <span className="text-[17px] font-bold uppercase">
                        {dragging ? "Drop to add it" : "Choose a file or drag it here"}
                      </span>
                      <span className="font-mono text-[11px] text-faint">
                        PDF, Word, TXT, Markdown or a photo of a page · up to {meta?.max_upload_mb ?? 20} MB
                      </span>
                    </button>
                  )}
                  {uploadError && (
                    <p className="mt-4 rounded-xl border-2 border-ink bg-card px-3 py-2 text-left text-sm text-muted">
                      <span className="font-bold text-ink uppercase">Couldn&apos;t add the file.</span> {uploadError}
                    </p>
                  )}
                </div>
              </Welcome>
            ) : turns.length === 0 ? (
              <Welcome
                // A new key per heading: SplitText rewrites the heading, so it must remount to change.
                key={selectedSources.length === 0 ? "select" : "ready"}
                eyebrow={selectedSources.length === 0 ? "[02] Pick a source" : "[03] Ask"}
                title={selectedSources.length === 0 ? "Select a source to begin" : "What would you like to know?"}
                // Room on the right for the summary card, which is open from 1280 px up.
                className="pt-10 sm:pt-16 xl:pr-44"
              >
                <p data-intro className="mt-5 font-mono text-[12.5px] text-faint">
                  {selectedSources.length === 0
                    ? "Tick a file in Sources"
                    : `Ask anything about ${selectedSources.map((s) => s.filename).join(", ")}`}
                </p>
              </Welcome>
            ) : (
              <div ref={conversation} className="space-y-10">
                {turns.map((turn) => (
                  <ChatTurn key={turn.id} turn={turn} animate={turn.id === lastId} onGrow={followBottom} />
                ))}
              </div>
            )}
          </div>
        </main>

        <footer className="relative shrink-0 px-4 pt-1 pb-3">
          {/* Fade so the conversation scrolls away under the composer instead of being cut. */}
          <div aria-hidden className="pointer-events-none absolute inset-x-0 -top-8 h-8 bg-gradient-to-t from-bg to-transparent" />
          <div data-intro data-intro-composer className="mx-auto max-w-3xl">
            <form
              onSubmit={(e) => {
                e.preventDefault();
                run(question);
              }}
              data-composer-form
              onFocus={() => focusComposer(true)}
              onBlur={(e) => !e.currentTarget.contains(e.relatedTarget as Node | null) && focusComposer(false)}
              className="brut flex items-end gap-2 rounded-2xl border-2 border-ink bg-card py-2 pr-2 pl-4"
            >
              <textarea
                ref={textarea}
                rows={1}
                value={question}
                onChange={(e) => {
                  setQuestion(e.target.value);
                  e.target.style.height = "";
                  e.target.style.height = `${Math.min(e.target.scrollHeight, 200)}px`;
                }}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
                    e.preventDefault();
                    run(question);
                  }
                }}
                disabled={selectedSources.length === 0}
                placeholder={
                  sources.length === 0
                    ? "Add a source to start"
                    : selectedSources.length === 0
                      ? "Select a source first"
                      : "Ask anything about your sources"
                }
                className="max-h-[200px] min-w-0 flex-1 resize-none bg-transparent py-2 text-[15.5px] leading-6 outline-none placeholder:text-faint"
                aria-label="Your question"
              />
              <SettingsMenu
                meta={meta}
                strategy={strategy}
                generate={generate}
                compare={compare}
                onStrategy={setStrategy}
                onGenerate={setGenerate}
                onCompare={setCompare}
              />
              <button
                ref={sendButton}
                type="submit"
                disabled={!canAsk || !question.trim()}
                data-press="0"
                data-color="blue"
                className="grid h-10 w-10 shrink-0 place-items-center overflow-hidden rounded-xl border-2 border-ink bg-ink text-card disabled:opacity-25"
                aria-label="Send"
              >
                <ArrowUp size={19} strokeWidth={2.5} />
              </button>
            </form>
            <p className="mt-3 text-center font-mono text-[10.5px] text-faint">
              Answers come only from your selected sources and can still be wrong. Check the citations.
            </p>
          </div>
        </footer>
      </div>

    </div>
  );
}
