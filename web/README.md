# web/ — Next.js notebook UI

The frontend for *Grounded Notebook*: a NotebookLM-style page with a **Sources** panel (add, tick,
remove), a **chat** that searches the ticked sources with the chosen search algorithm (BFS, DFS,
greedy best-first, beam search, hill climbing), and a right-hand panel with the algorithm picker,
settings, summaries, how it works and the benchmark table. It only draws: every decision (search,
answer, footnote numbers, search costs, case studies) comes from the FastAPI layer in `../api/`.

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
| `src/lib/api.ts` | typed client: `getMeta`, `getSources`, `addSource`, `removeSource`, `ask`; types mirror `api/schemas.py` |
| `src/components/Notebook.tsx` | page state (algorithm, Compare, write answers); Compare runs the other algorithms search-only, one after another, then the chosen one with the LLM; Sources and Guide side columns (open on desktop at first load, collapsible; slide-over on phones); empty, welcome (case-study cards) and chat views; ChatGPT-style composer (Enter sends, Shift+Enter new line, auto-grow) with case-study chips; drop-anywhere upload; follows the conversation while it types |
| `src/components/SourcesPanel.tsx` | add, include / exclude, select all, remove, guide status |
| `src/components/ChatTurn.tsx` | one exchange: user bubble (right), assistant reply (left) with a thinking shimmer, typed text, superscript citations (click → quote inline); "not found" replies show what is missing and the model's own answer under a general-knowledge label; then the search-cost line, the comparison table (Compare mode), expected behaviour and the collapsible search path + passages |
| `src/components/SearchStats.tsx` | one line: algorithm, family, nodes expanded of total, max frontier, ms, goals found (BFS/DFS) |
| `src/components/CompareTable.tsx` | Compare mode: all five algorithms on the same question (search only), fewest-expanded marked |
| `src/components/Evidence.tsx` | the first nodes expanded (search path) and the 5 passages with their scores (keyword share or heuristic promise) |
| `src/components/GuidePanel.tsx` | algorithm picker grouped by family (uninformed / informed / local), Compare and "write answers" switches, model, source summaries, how it works, benchmark table from `/api/meta` |

## Design

Chat-first and **black and white only**: white (near-black in dark mode), greys, no accent colour.
Status is carried by icons and weight, not colour (the `good/warn/bad/accent` tokens are greys).
Sources (left) and Guide (right) are side columns, open at first load on desktop and collapsible
from their headers or the top bar; on phones they start closed and slide over the chat. The chat
reads like ChatGPT/Claude: grey user bubbles on the right, assistant replies on the left, typed
out, with citations, the search-cost line and evidence appearing once the typing finishes. Tokens
live in `globals.css` (`--bg --surface --ink --muted --faint --line …`). Icons: `lucide-react`
(pinned).

Next.js 16 (App Router), React 19, TypeScript, Tailwind CSS v4, `lucide-react` icons. No component library.
