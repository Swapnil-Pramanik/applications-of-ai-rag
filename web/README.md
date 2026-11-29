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
| `src/app/globals.css` | light-mode black-and-white tokens (`--bg` page, `--card` raised surfaces, `--shadow-sm/lg` elevation), Tailwind v4 theme, `[data-intro]` (hidden until GSAP reveals it), `.dot-grid` backdrop, `caret` (typing cursor) and `shimmer` (thinking) |
| `src/lib/motion.ts` | GSAP set-up: registers `useGSAP` and `SplitText`, default ease, `reducedMotion()`, `revealIntro()` and `exit()` (play an exit animation, then unmount) |
| `src/app/page.tsx` | renders `Notebook` |
| `src/lib/markdown.tsx` | the small Markdown answers may use: `renderInline` (**bold**, *italic*, `code`; while typing, an opened marker formats the rest so no asterisks flash) and `parseTable` (pipe tables; numeric columns right-aligned) |
| `src/lib/useTypewriter.ts` | reveals an answer character by character (~2.5 s max; instant with reduced motion). Presentational only: the API returns the full answer |
| `src/lib/api.ts` | typed client: `getMeta`, `getSources`, `addSource` (XHR for byte progress + polls `/api/uploads/{id}`), `removeSource`, `ask`; types mirror `api/schemas.py` |
| `src/components/Notebook.tsx` | page state (strategy, Compare, write answers); sends the last 3 answered turns as `history`; Compare asks the question with each of the three strategies, one after another; the Sources side column (open on desktop at first load, collapsible; slide-over on phones) and the floating `SummaryCard`; empty (drop zone or upload progress), welcome ("What would you like to know?", no suggested questions) and chat views; ChatGPT-style composer (Enter sends, Shift+Enter new line, auto-grow); drop-anywhere upload; follows the conversation while it types |
| `src/components/UploadProgress.tsx` | a file being added: name, size, progress bar and what is happening ("Uploading 40%", "Reading page 12 of 40", "Indexing passages 96 of 310", "Loading the AI models (first upload only)"); `describe(upload)` maps stages to the bar |
| `src/components/SourcesPanel.tsx` | add (shows the upload progress card while a file is being added), include / exclude, select all, remove, summary status |
| `src/components/AnswerBody.tsx` | lays an answer out like a chat app: consecutive bullet/numbered claims become one list, headings become section titles, a table claim becomes a real table (appears whole, rows stagger in); typed out in order with citation numbers after each finished block |
| `src/components/ChatTurn.tsx` | one exchange (`Understood` shows the rewritten question and the searches run when they differ from what was typed): user bubble (right), assistant reply (left) with a thinking shimmer, typed text, superscript citations (click → `CitationBubble` next to the number); a "Calculator" box with the working when the answer computed numbers; "Couldn't find this in your document" when not found; a note when the answer came from the second pass; then the step timings, the comparison table (Compare mode) and the collapsible retrieved passages |
| `src/components/CitationBubble.tsx` | the quoted passage for a clicked footnote number, as a bubble anchored next to it (below, or above when there is no room; kept inside the window; closes on Escape, outside click or scroll) |
| `src/components/Steps.tsx` | one line: strategy, category, understand / retrieve / answer / whole-document times, total, and any rate-limit wait (not counted) |
| `src/components/CompareTable.tsx` | Compare mode: the three strategies on the same question, with retrieve / answer / whole-doc / total seconds and the result; fastest marked |
| `src/components/Evidence.tsx` | the 5 passages the strategy retrieved, with scores (BM25, cosine or cross-encoder) |
| `src/components/Welcome.tsx` | welcome heading whose letters rise in (SplitText), then the rest of the welcome block; `data-bob` items float |
| `src/components/Backdrop.tsx` | decorative backdrop behind the chat: a dot grid and three soft grey glows drifting slowly |
| `src/components/CountUp.tsx` | a number that counts up to its value, keeping its formatting (calculator results, timings, upload %) |
| `src/components/SettingsMenu.tsx` | the sliders button inside the message box (shows the current strategy) and the menu it opens above it: the three strategies with their category and a one-line explanation, Compare all three and Write answers switches, the model name; closes on Escape or an outside click |
| `src/components/SummaryCard.tsx` | floating rounded card in the top-right corner with each selected source's summary; open by default from 1280 px wide, a folded pill below that; click the header to fold or unfold; folds itself when the conversation starts, and is only as wide as its label when folded |

## Design

Chat-first, **light mode only, black and white only**: an off-white page (`#fafafa`) with pure-white
surfaces raised by soft shadows (elevation by shadow, never by darkness), hairline borders, near-black
text and greys that keep AA contrast. No dark panels and no accent colour.
Status is carried by icons and weight, not colour (the `good/warn/bad/accent` tokens are greys).
Two areas only: Sources (left) is a side column, open at first load on desktop and collapsible from
its header or the top bar (on phones it starts closed and slides over the chat), and the chat.
Settings live in a menu inside the message box; the summary floats top-right in a rounded card. The chat
reads like ChatGPT/Claude: grey user bubbles on the right, assistant replies on the left, typed
out, with citations, the step timings and evidence appearing once the typing finishes. Tokens
live in `globals.css` (`--bg --surface --ink --muted --faint --line …`). Icons: `lucide-react`
(pinned).

**Motion (GSAP, `gsap` + `@gsap/react`, pinned).** Every animation starts from or ends at the
element's normal state, so it is decoration only, and none plays when the OS asks for reduced
motion. What moves:
- First load: the Sources column slides in, the header drops, the message box rises with a spring.
- Welcome headings: letters rise into place (SplitText), the subtitle and upload area follow; the upload icon floats; the drop area leans in while a file is dragged over.
- Backdrop: soft grey glows drift behind a dot grid.
- Sources: rows slide in when added and fold away when removed; the checkbox springs when ticked.
- Upload: the card springs in, the bar eases to each value with a sheen sweeping across it, and the percentage counts up.
- Chat: your question slides in from the right; the assistant mark spins in and breathes (with a ripple) while it searches; citation numbers pop in as their sentence finishes; the calculator card and its rows stagger in and the results count up; the notes and timings stagger in; the total time counts up; retrieved passages unfold.
- Compare: rows slide in, then speed bars grow to each strategy's time and the fastest marker pops.
- Send: the arrow flies out and back and the button bounces. New chat: the conversation blurs away.
- Settings menu: grows out of the button while the sliders icon turns; a pill slides to the chosen strategy and its tick pops; the switch knobs spring across. It closes with a short exit animation.
- Summary card: drops in from the corner; unfolds and folds with height animations.
- Citation bubble: grows out of the clicked number.

Next.js 16 (App Router), React 19, TypeScript, Tailwind CSS v4, `lucide-react` icons, GSAP 3.13 (`gsap`, `@gsap/react`) for motion. No component library.
