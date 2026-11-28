# web/ — Next.js notebook UI

The frontend for *Grounded Notebook*: a NotebookLM-style page with a **Sources** panel (add, tick,
remove), a **chat** that answers only from the ticked sources using the chosen retrieval strategy
(uninformed keyword search, informed semantic search, or informed + reranked hybrid), and a
right-hand panel with the strategy picker, settings, summaries, how it works and the benchmark
table. It only draws: every decision (retrieval, answer, whole-document fallback, footnote numbers,
timings, upload progress) comes from the FastAPI layer in `../api/`.

```bash
make api          # terminal 1, from the repo root: API on http://localhost:8000
make web          # terminal 2: this app on http://localhost:3000
```

The API URL defaults to `http://localhost:8000`; override it with `NEXT_PUBLIC_API_URL`. The
browser calls the API directly (the API allows CORS from `localhost:3000`), with no Next.js proxy, so
a slow Gemini call (up to ~45 s on the free tier) cannot hit a proxy timeout.

| File | Responsibility |
|---|---|
| `src/app/layout.tsx` | Inter font, metadata, `suppressHydrationWarning` on `<html>` (extension attributes) |
| `src/app/globals.css` | black-and-white tokens (light + dark), Tailwind v4 theme, `fade-up`, `caret` (typing cursor) and `shimmer` (thinking) |
| `src/app/page.tsx` | renders `Notebook` |
| `src/lib/useTypewriter.ts` | reveals an answer character by character (~2.5 s max; instant with reduced motion). Presentational only: the API returns the full answer |
| `src/lib/api.ts` | typed client: `getMeta`, `getSources`, `addSource` (XHR for byte progress + polls `/api/uploads/{id}`), `removeSource`, `ask`; types mirror `api/schemas.py` |
| `src/components/Notebook.tsx` | page state (strategy, Compare, write answers); sends the last 3 answered turns as `history`; Compare asks the question with each of the three strategies, one after another; Sources and Guide side columns (open on desktop at first load, collapsible; slide-over on phones); empty (drop zone or upload progress), welcome ("What would you like to know?", no suggested questions) and chat views; ChatGPT-style composer (Enter sends, Shift+Enter new line, auto-grow); drop-anywhere upload; follows the conversation while it types |
| `src/components/UploadProgress.tsx` | a file being added: name, size, progress bar and what is happening ("Uploading 40%", "Reading page 12 of 40", "Indexing passages 96 of 310", "Loading the AI models (first upload only)"); `describe(upload)` maps stages to the bar |
| `src/components/SourcesPanel.tsx` | add (shows the upload progress card while a file is being added), include / exclude, select all, remove, summary status |
| `src/components/ChatTurn.tsx` | one exchange (`Understood` shows the rewritten question and the searches run when they differ from what was typed): user bubble (right), assistant reply (left) with a thinking shimmer, typed text, superscript citations (click → `CitationBubble` next to the number); a "Calculator" box with the working when the answer computed numbers; "Couldn't find this in your document" when not found; a note when the answer came from the second pass; then the step timings, the comparison table (Compare mode) and the collapsible retrieved passages |
| `src/components/CitationBubble.tsx` | the quoted passage for a clicked footnote number, as a bubble anchored next to it (below, or above when there is no room; kept inside the window; closes on Escape, outside click or scroll) |
| `src/components/Steps.tsx` | one line: strategy, category, understand / retrieve / answer / whole-document times, total, and any rate-limit wait (not counted) |
| `src/components/CompareTable.tsx` | Compare mode: the three strategies on the same question, with retrieve / answer / whole-doc / total seconds and the result; fastest marked |
| `src/components/Evidence.tsx` | the 5 passages the strategy retrieved, with scores (BM25, cosine or cross-encoder) |
| `src/components/GuidePanel.tsx` | strategy picker (one per category, with a one-line explanation), Compare and "write answers" switches, model, source summaries, how it works, benchmark table from `/api/meta` |

## Design

Chat-first and **black and white only**: white (near-black in dark mode), greys, no accent colour.
Status is carried by icons and weight, not colour (the `good/warn/bad/accent` tokens are greys).
Sources (left) and Guide (right) are side columns, open at first load on desktop and collapsible
from their headers or the top bar; on phones they start closed and slide over the chat. The chat
reads like ChatGPT/Claude: grey user bubbles on the right, assistant replies on the left, typed
out, with citations, the step timings and evidence appearing once the typing finishes. Tokens
live in `globals.css` (`--bg --surface --ink --muted --faint --line …`). Icons: `lucide-react`
(pinned).

Next.js 16 (App Router), React 19, TypeScript, Tailwind CSS v4, `lucide-react` icons. No component library.
