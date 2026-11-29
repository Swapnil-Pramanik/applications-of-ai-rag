"use client";

import { Check, FileText, Plus, X } from "lucide-react";
import { useRef } from "react";

import UploadProgress, { type Upload } from "@/components/UploadProgress";
import type { Source } from "@/lib/api";
import { drawIn, exit, gsap, reducedMotion, useGSAP } from "@/lib/motion";

interface Props {
  sources: Source[];
  selected: Set<string>;
  upload: Upload | null;
  uploadError: string | null;
  onToggle: (filename: string) => void;
  onToggleAll: () => void;
  onPick: () => void;
  onRemove: (filename: string) => Promise<void>;
}

/** One source: slides in when added, folds away when removed, and its tick pops. */
function SourceRow({
  source: s,
  on,
  index,
  onToggle,
  onRemove,
}: {
  source: Source;
  on: boolean;
  index: number;
  onToggle: () => void;
  onRemove: () => Promise<void>;
}) {
  const row = useRef<HTMLLIElement>(null);
  const box = useRef<HTMLButtonElement>(null);
  const mounted = useRef(false);

  useGSAP(
    () => {
      if (reducedMotion()) return;
      gsap.from(row.current, { height: 0, opacity: 0, x: -24, duration: 0.6, delay: 0.3 + index * 0.06, clearProps: "height" });
    },
    { scope: row },
  );
  useGSAP(
    () => {
      if (!mounted.current) {
        mounted.current = true;
        return;
      }
      if (reducedMotion()) return;
      gsap.fromTo(box.current, { scale: 0.7, rotate: on ? -12 : 12 }, { scale: 1, rotate: 0, duration: 0.6, ease: "elastic.out(1.2, 0.4)" });
      if (on) drawIn(box.current, { duration: 0.4 });
    },
    { dependencies: [on] },
  );

  return (
    <li ref={row} className="group flex items-center gap-2.5 overflow-hidden rounded-xl px-2 py-2.5 transition-colors hover:bg-pop-yellow/35">
      <FileText size={16} className="shrink-0" />
      <button type="button" onClick={onToggle} className="min-w-0 flex-1 text-left" aria-pressed={on}>
        <div className={`truncate text-sm font-bold transition-colors ${on ? "text-ink" : "text-faint line-through"}`} title={s.filename}>
          {s.filename}
        </div>
        <div className="font-mono text-[11px] text-faint">
          {s.chunks} passages
          {s.ocr_pages > 0 && " · read by OCR"}
          {s.figures > 0 && ` · ${s.figures} chart${s.figures === 1 ? "" : "s"} read`}
          {s.guide_status === "pending" && " · writing summary…"}
          {s.guide_status === "failed" && " · no summary"}
        </div>
      </button>
      <button
        type="button"
        onClick={() =>
          exit(row.current, { height: 0, opacity: 0, x: -16, paddingTop: 0, paddingBottom: 0, duration: 0.3 }, async () => {
            await onRemove();
            // Still here: removing failed, so put the row back.
            gsap.set(row.current, { clearProps: "all" });
          })
        }
        data-press="0"
        data-color="pink"
        className="grid h-6 w-6 place-items-center rounded-md border-2 border-ink bg-card opacity-0 group-hover:opacity-100 focus:opacity-100"
        aria-label={`Remove ${s.filename}`}
      >
        <X size={12} strokeWidth={3} />
      </button>
      <button
        ref={box}
        type="button"
        onClick={onToggle}
        data-press="0"
        data-color="green"
        className={`grid h-5 w-5 shrink-0 place-items-center rounded-md border-2 border-ink ${
          on ? "bg-ink text-card" : "bg-card"
        }`}
        aria-label={`${on ? "Exclude" : "Include"} ${s.filename}`}
      >
        {on && <Check size={12} strokeWidth={3.5} />}
      </button>
    </li>
  );
}

export default function SourcesPanel(props: Props) {
  const { sources, selected, upload, uploadError } = props;
  const allSelected = sources.length > 0 && sources.every((s) => selected.has(s.filename));

  return (
    <div className="space-y-4">
      {upload ? (
        <UploadProgress upload={upload} />
      ) : (
        <button
          type="button"
          data-press="0"
          data-color="green"
          onClick={props.onPick}
          className="group flex w-full items-center justify-center gap-2 rounded-xl border-2 border-ink bg-card py-2.5"
        >
          <Plus size={15} strokeWidth={3} className="transition-transform duration-500 ease-[cubic-bezier(0.16,1,0.3,1)] group-hover:rotate-180" />
          <span className="label">Add source</span>
        </button>
      )}
      {uploadError && <p className="rounded-lg border-2 border-ink px-2 py-1.5 text-xs text-muted">{uploadError}</p>}

      {sources.length > 0 && (
        <div>
          <div className="mb-1 flex items-center justify-between border-b-2 border-ink pb-1.5">
            <span className="label text-faint">
              {selected.size}/{sources.length} selected
            </span>
            <button type="button" onClick={props.onToggleAll} className="label rounded px-1 underline decoration-2 underline-offset-4 transition-colors hover:bg-pop-yellow hover:no-underline">
              {allSelected ? "Deselect all" : "Select all"}
            </button>
          </div>
          <ul>
            {sources.map((s, i) => (
              <SourceRow
                key={s.filename}
                source={s}
                index={i}
                on={selected.has(s.filename)}
                onToggle={() => props.onToggle(s.filename)}
                onRemove={() => props.onRemove(s.filename)}
              />
            ))}
          </ul>
        </div>
      )}
    </div>
  );
}
