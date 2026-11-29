# web/ — Next.js notebook UI

The frontend for *Grounded Notebook*: a NotebookLM-style page with a **Sources** panel (add, tick,
remove), a **chat** that answers only from the ticked sources using the chosen retrieval strategy
(uninformed keyword search, informed semantic search, or informed + reranked hybrid), and a
settings menu inside the message box (the sliders icon) for the strategy and switches. A floating
card in the top-right corner shows the summary of the selected sources. It only draws: every decision (retrieval, answer, whole-document fallback, footnote numbers,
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
| `src/app/globals.css` | black-and-white tokens (always light, plus `.inverse` for the dark elements), Tailwind v4 theme, `fade-up`, `caret` (typing cursor) and `shimmer` (thinking) |
| `src/app/page.tsx` | renders `Notebook` |
| `src/lib/useTypewriter.ts` | reveals an answer character by character (~2.5 s max; instant with reduced motion). Presentational only: the API returns the full answer |
| `src/lib/api.ts` | typed client: `getMeta`, `getSources`, `addSource` (XHR for byte progress + polls `/api/uploads/{id}`), `removeSource`, `ask`; types mirror `api/schemas.py` |
| `src/components/Notebook.tsx` | page state (strategy, Compare, write answers); sends the last 3 answered turns as `history`; Compare asks the question with each of the three strategies, one after another; the Sources side column (open on desktop at first load, collapsible; slide-over on phones) and the floating `SummaryCard`; empty (drop zone or upload progress), welcome ("What would you like to know?", no suggested questions) and chat views; ChatGPT-style composer (Enter sends, Shift+Enter new line, auto-grow); drop-anywhere upload; follows the conversation while it types |
| `src/components/UploadProgress.tsx` | a file being added: name, size, progress bar and what is happening ("Uploading 40%", "Reading page 12 of 40", "Indexing passages 96 of 310", "Loading the AI models (first upload only)"); `describe(upload)` maps stages to the bar |
| `src/components/SourcesPanel.tsx` | add (shows the upload progress card while a file is being added), include / exclude, select all, remove, summary status |
| `src/components/ChatTurn.tsx` | one exchange (`Understood` shows the rewritten question and the searches run when they differ from what was typed): user bubble (right), assistant reply (left) with a thinking shimmer, typed text, superscript citations (click → `CitationBubble` next to the number); a "Calculator" box with the working when the answer computed numbers; "Couldn't find this in your document" when not found; a note when the answer came from the second pass; then the step timings, the comparison table (Compare mode) and the collapsible retrieved passages |
| `src/components/CitationBubble.tsx` | the quoted passage for a clicked footnote number, as a bubble anchored next to it (below, or above when there is no room; kept inside the window; closes on Escape, outside click or scroll) |
| `src/components/Steps.tsx` | one line: strategy, category, understand / retrieve / answer / whole-document times, total, and any rate-limit wait (not counted) |
| `src/components/CompareTable.tsx` | Compare mode: the three strategies on the same question, with retrieve / answer / whole-doc / total seconds and the result; fastest marked |
| `src/components/Evidence.tsx` | the 5 passages the strategy retrieved, with scores (BM25, cosine or cross-encoder) |
| `src/components/SettingsMenu.tsx` | the sliders button inside the message box (shows the current strategy) and the menu it opens above it: the three strategies with their category and a one-line explanation, Compare all three and Write answers switches, the model name; closes on Escape or an outside click |
| `src/components/SummaryCard.tsx` | floating rounded card in the top-right corner with each selected source's summary; open by default from 1280 px wide, a folded pill below that; click the header to fold or unfold |

## Design

Chat-first and **black and white only**, always in light mode: a white page with dark elements (the Sources column, the message box and its settings menu, your questions, the summary card and the citation bubble), greys, no accent colour. The dark elements use the same utilities inside an `.inverse` wrapper, which redefines the colour tokens.
Status is carried by icons and weight, not colour (the `good/warn/bad/accent` tokens are greys).
Two areas only: Sources (left) is a side column, open at first load on desktop and collapsible from
its header or the top bar (on phones it starts closed and slides over the chat), and the chat.
Settings live in a menu inside the message box; the summary floats top-right in a rounded card. The chat
reads like ChatGPT/Claude: grey user bubbles on the right, assistant replies on the left, typed
out, with citations, the step timings and evidence appearing once the typing finishes. Tokens
live in `globals.css` (`--bg --surface --ink --muted --faint --line …`). Icons: `lucide-react`
(pinned).

Next.js 16 (App Router), React 19, TypeScript, Tailwind CSS v4, `lucide-react` icons. No component library.
