"use client";

import { Check, FileText, Plus, X } from "lucide-react";
import { useRef } from "react";

import UploadProgress, { type Upload } from "@/components/UploadProgress";
import type { Source } from "@/lib/api";
import { exit, gsap, reducedMotion, useGSAP } from "@/lib/motion";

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
      gsap.from(row.current, { height: 0, opacity: 0, x: -16, duration: 0.5, delay: 0.3 + index * 0.06, clearProps: "height" });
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
      gsap.fromTo(box.current, { scale: 0.6 }, { scale: 1, duration: 0.5, ease: "elastic.out(1.2, 0.4)" });
      if (on) gsap.from(box.current!.querySelector("svg"), { scale: 0, rotate: -45, duration: 0.4, ease: "back.out(3)" });
    },
    { dependencies: [on] },
  );

  return (
    <li ref={row} className="group flex items-center gap-2 overflow-hidden rounded-lg px-2 py-2 transition-colors hover:bg-surface">
      <FileText size={16} className="shrink-0 text-faint" />
      <button type="button" onClick={onToggle} className="min-w-0 flex-1 text-left" aria-pressed={on}>
        <div className={`truncate text-sm transition-colors ${on ? "text-ink" : "text-faint"}`} title={s.filename}>
          {s.filename}
        </div>
        <div className="text-xs text-faint">
          {s.chunks} passages
          {s.ocr_pages > 0 && " · read by OCR"}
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
        className="rounded p-0.5 text-faint opacity-0 group-hover:opacity-100 hover:text-bad focus:opacity-100"
        aria-label={`Remove ${s.filename}`}
      >
        <X size={14} />
      </button>
      <button
        ref={box}
        type="button"
        onClick={onToggle}
        className={`grid h-4 w-4 shrink-0 place-items-center rounded border transition-colors ${
          on ? "border-ink bg-ink text-card" : "border-faint bg-card"
        }`}
        aria-label={`${on ? "Exclude" : "Include"} ${s.filename}`}
      >
        {on && <Check size={11} strokeWidth={3} />}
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
          onClick={props.onPick}
          className="group flex w-full items-center justify-center gap-2 rounded-xl border border-dashed border-faint/60 py-2.5 text-sm font-medium transition-colors hover:border-faint hover:bg-surface"
        >
          <Plus size={15} className="transition-transform duration-300 group-hover:rotate-90" />
          Add source
        </button>
      )}
      {uploadError && <p className="text-xs text-muted">{uploadError}</p>}

      {sources.length > 0 && (
        <div>
          <button
            type="button"
            onClick={props.onToggleAll}
            className="mb-1 px-2 text-xs text-muted hover:text-ink"
          >
            {allSelected ? "Deselect all" : "Select all"}
          </button>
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
