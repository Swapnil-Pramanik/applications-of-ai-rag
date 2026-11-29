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
| `src/app/layout.tsx` | Space Grotesk (`--font-grotesk`, headings and text) and JetBrains Mono (`--font-jetbrains`, labels and numbers), metadata, `suppressHydrationWarning` on `<html>` (extension attributes) |
| `src/app/globals.css` | tokens (`--bg` page, `--card` boxes, `--ink` text, borders and shadows; `--pop-yellow/blue/pink/green/orange` interaction colours, exposed as `bg-pop-*`), Tailwind v4 theme, hard shadows `.brut-sm/.brut/.brut-lg` for floating pieces (plain classes so GSAP can tween one shadow), `.label` (mono caps), focus outline, `[data-intro]` (hidden until GSAP reveals it), `.grid-paper` backdrop, `.stripes` (speed bars) and `.stripes-pop` (upload bar), `caret` and `blink` |
| `src/lib/motion.ts` | GSAP set-up: registers `useGSAP`, `SplitText`, `DrawSVGPlugin`, `ScrambleTextPlugin`, `Flip`; `POP` (the interaction colours); `usePress()` (press physics and colour for every `[data-press]` element via document listeners; the value is the resting shadow depth, `data-color` picks the fill), `stamp()` (a box lands and its shadow settles), `drawIn()` (icon strokes draw), `scramble()` (text resolves from block characters), `shadow(d)`, `reducedMotion()`, `revealIntro()`, `exit()` |
| `src/app/page.tsx` | renders `Notebook` |
| `src/lib/markdown.tsx` | the small Markdown answers may use: `renderInline` (**bold**, *italic*, `code`; while typing, an opened marker formats the rest so no asterisks flash) and `parseTable` (pipe tables; numeric columns right-aligned) |
| `src/lib/useTypewriter.ts` | reveals an answer character by character (~2.5 s max; instant with reduced motion). Presentational only: the API returns the full answer |
| `src/lib/api.ts` | typed client: `getMeta`, `getSources`, `addSource` (XHR for byte progress + polls `/api/uploads/{id}`), `removeSource`, `ask`; types mirror `api/schemas.py` |
| `src/components/Notebook.tsx` | page state (strategy, Compare, write answers); sends the last 3 answered turns as `history`; Compare asks the question with each of the three strategies, one after another; the Sources side column (open on desktop at first load, collapsible; slide-over on phones) and the floating `SummaryCard`; empty (drop zone or upload progress), welcome ("What would you like to know?", no suggested questions) and chat views; ChatGPT-style composer (Enter sends, Shift+Enter new line, auto-grow); drop-anywhere upload; follows the conversation while it types |
| `src/components/UploadProgress.tsx` | a file being added: name, size, progress bar and what is happening ("Uploading 40%", "Reading page 12 of 40", "Reading chart 2 of 6 (vision model)", "Indexing passages 96 of 310", "Loading the AI models (first upload only)"); `describe(upload)` maps stages to the bar |
| `src/components/SourcesPanel.tsx` | add (shows the upload progress card while a file is being added), include / exclude, select all, remove, summary status, "N charts read" |
| `src/components/AnswerBody.tsx` | lays an answer out like a chat app: consecutive bullet/numbered claims become one list, headings become section titles, a table claim becomes a real table (appears whole, rows stagger in), a chart claim becomes an `AnswerChart`; typed out in order with citation numbers after each finished block |
| `src/components/ChatTurn.tsx` | one exchange (`Understood` shows the rewritten question and the searches run when they differ from what was typed): your question in a bordered box (right), assistant reply (left) with a scrambled status line and a four-cell loader while it works, typed text, superscript citations (click → `CitationBubble` next to the number); a "Calculator" box with the working when the answer computed numbers; "Couldn't find this in your document" when not found; then a "How this answer was found" panel, folded by default under a dashed rule so it is never mistaken for the answer (one line: strategy and total time), which unfolds to a note when the answer came from the second pass, the rewritten question and searches, the step timings, the comparison table (Compare mode) and the collapsible retrieved passages |
| `src/components/CitationBubble.tsx` | the quoted passage for a clicked footnote number, as a bubble anchored next to it (below, or above when there is no room; kept inside the window; closes on Escape, outside click or scroll) |
| `src/components/Steps.tsx` | one line: strategy, category, understand / retrieve / answer / whole-document times, total, and any rate-limit wait (not counted) |
| `src/components/CompareTable.tsx` | Compare mode: one row per strategy (no wide table, so no sideways scrolling): name and total time, a speed bar (longest = slowest), then retrieve / answer / whole-doc times and the result; fastest and the shown answer marked |
| `src/components/Evidence.tsx` | the 5 passages the strategy retrieved, with scores (BM25, cosine or cross-encoder) |
| `src/components/AnswerChart.tsx` | an answer's numbers as a bar, line or pie chart, drawn as SVG at the real width (no chart library): black and white at rest (series told apart by solid / hatched / white fills or dash patterns), the hovered bar/point/slice fills with a pop colour and shows its value; bars grow, lines sweep in (clip reveal, keeping dashes), points pop, slices sweep (DrawSVG); "Table" switches to the numbers; ≈ values (estimated from a figure) are dashed and footnoted; the pie legend moves under the donut on narrow screens |
| `src/components/Welcome.tsx` | numbered mono eyebrow that scrambles in, then a big caps heading whose letters punch up (SplitText), then the rest of the welcome block; `data-draw` icons draw, `data-bob` items float |
| `src/components/Backdrop.tsx` | decorative backdrop behind the chat: graph paper and three faint outlined shapes that turn, drift and lean away from the pointer |
| `src/components/Marquee.tsx` | endless ticker strip under the header on the welcome screens (what the app does); slows under the pointer |
| `src/components/CountUp.tsx` | a number that counts up to its value, keeping its formatting (calculator results, timings, upload %) |
| `src/components/SettingsMenu.tsx` | the sliders button inside the message box (shows the current strategy) and the menu it opens above it: the three strategies with their category and a one-line explanation, Compare all three and Write answers switches, the model name; closes on Escape or an outside click |
| `src/components/SummaryCard.tsx` | floating bordered box in the top-right corner with each selected source's summary; open by default from 1280 px wide, folded to its header below that; click the header to fold or unfold (the card morphs with GSAP Flip); folds itself when the conversation starts, and is only as wide as its label when folded |

## Design

Chat-first, **soft brutalism, light mode only**: a light grey page (`#ededed`) with graph paper,
white boxes drawn with 2 px black borders and rounded corners, Space Grotesk headings in capitals and
JetBrains Mono for labels, numbers and metadata. Hard offset shadows only on the floating pieces (the
message box, settings menu, summary card and citation bubble); everything else rests flat.
**At rest the page is black and white.** Colour (`--pop-yellow/blue/pink/green/orange`) appears only
while the reader interacts: a hovered or pressed control fills with its colour, the focused message box
gets a blue shadow, a dragged file turns the drop area blue, the loader runs a colour wave while an
answer is found, an open citation is pink, the open settings menu shows the chosen strategy in yellow
and switches in green, and hovered rows (sources, table rows, compare rows, passages) tint yellow.
Black text keeps AA contrast on every pop colour.
Two areas only: Sources (left) is a side column, open at first load on desktop and collapsible from
its header or the top bar (on phones it starts closed and slides over the chat), and the chat.
Settings live in a menu inside the message box; the summary floats top-right. The chat reads like
ChatGPT/Claude: your question in a rounded box on the right, assistant replies on the left, typed
out, with citation numbers, the step timings and evidence appearing once the typing finishes. Tokens
live in `globals.css`. Icons: `lucide-react` (pinned).

**Motion (GSAP, `gsap` + `@gsap/react`, pinned).** Hard shapes, smooth motion: mostly `expo.out`
eases. Every animation starts from or ends at the element's normal state, so it is decoration only,
and none plays when the OS asks for reduced motion. What moves:
- Every button (`data-press`): lifts up-left on hover as a shadow appears and it fills with its colour, sinks flat into the page when pressed, springs back on release; leaving fades it back to black and white.
- First load: the Sources column slides in, the header items drop, the message box rises and lands with its shadow growing. Focusing the message box lifts it and turns its shadow blue.
- Welcome: the `[01]` eyebrow resolves out of block characters, the heading's letters punch up, the upload icon draws itself and floats; the drop area tilts and turns blue while a file is dragged over. A ticker scrolls under the header.
- Backdrop: outlined shapes turn and drift and lean away from the pointer.
- Sources: rows slide in when added and fold away when removed; the checkbox springs and its tick draws.
- Upload: the card lands, the green-and-yellow striped bar eases to each value while its stripes march, and the percentage counts up.
- Chat: your question slides in and lands; the black "G" mark turns a quarter at a time while it searches (and rolls on to upright when done) beside a status line that resolves out of block characters and a four-cell loader with a colour wave; citation numbers pop in; boxes (tables, calculator, compare) land and settle flat; table rows, list items and notes stagger in; results and the total count up; the passages toggle's plus turns into a cross.
- "How this answer was found": the panel grows to its height and its rows fade up; folding shrinks it away; the chevron turns.
- Compare: rows slide in, then speed bars (solid for the chosen strategy, striped for the others; blue under the pointer) grow and the "Fastest" tag pops.
- Send: the arrow flies out and back. New chat: the conversation slides away.
- Settings menu: lands above the button while the sliders icon turns; a yellow block slides to the chosen strategy and its tick draws; the switch knobs spring across; the button's label scrambles to the new strategy.
- Summary card: lands in the corner; folding and unfolding morph its width and height together (Flip), with the text fading out first and back in after.
- Citation bubble: grows out of the clicked number.

Next.js 16 (App Router), React 19, TypeScript, Tailwind CSS v4, `lucide-react` icons, GSAP 3.13 (`gsap`, `@gsap/react`; SplitText, DrawSVG, ScrambleText and Flip ship free in the `gsap` package) for motion. No component library.
