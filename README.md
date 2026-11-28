# Grounded Notebook — Applications of AI Project

**A NotebookLM-style notebook built around the search algorithms of the AI syllabus.** Upload
PDFs, Word files, notes or photos of pages, tick which sources to use, pick a search algorithm and
ask a question. The documents become a **search tree**; the algorithm you pick walks it to find
the passages that answer you, and the app shows what it cost (nodes expanded, frontier size,
milliseconds). An LLM then answers from those passages, citing each claim.

| Family | Algorithms | How it picks the next node |
|---|---|---|
| **Uninformed** | Breadth-first (BFS), depth-first (DFS) | fixed order; the goal test is "does this passage contain the question's keywords?" |
| **Informed** | Greedy best-first, beam search | a heuristic h(n) estimates how promising each branch is |
| **Local** | Hill climbing (random restarts) | moves to the better neighbouring passage until stuck on a local maximum |

**No refusals.** If the passages a search found do not answer the question, the reply says
*"<algorithm> did not find the answer in your documents"*, says what is missing, and then gives the
model's own answer under a *"from the model's general knowledge, not your documents"* label.

**Compare mode** runs all five algorithms on the same question (search only, no extra LLM calls)
and shows their costs side by side.

**Nothing is trained or fine-tuned.** The BGE embedding model and the LLM are used as-is. The 18
ML papers in `data/papers/` are not training data: they are the **benchmark** the algorithms are
measured on (60 hand-verified questions, below). The app never shows them; it only searches what
you upload.

Adversarial search (minimax, alpha-beta) is deliberately **not** included: it needs two players
with opposing goals, and answering a question about a document has no opponent.

## How we know it works: 60 human-verified questions over 18 ML papers

`make eval-search` (no LLM calls, fully repeatable). *Found* = the 5 passages the search returns
contain the verified supporting text for the question.

**Searching one document** (the paper the question is about, the normal notebook use):

| Algorithm | Family | Found | Nodes expanded (mean) | Max frontier (mean) | Time ms (median) |
|---|---|---|---|---|---|
| Breadth-first search | uninformed | 33/60 (55%) | 167 | 165 | 0.1 |
| Depth-first search | uninformed | 33/60 (55%) | 163 | 19 | 0.1 |
| Greedy best-first search | informed | 33/60 (55%) | 17 | 71 | 6.8 |
| Beam search (width 3) | informed | 29/60 (48%) | 8 | 26 | 6.4 |
| Hill climbing (8 restarts) | local | 7/60 (12%) | 28 | 1 | 6.4 |

**Searching all 18 documents** (2,664 nodes, 2,277 passages):

| Algorithm | Family | Found | Nodes expanded (mean) | Max frontier (mean) | Time ms (median) |
|---|---|---|---|---|---|
| Breadth-first search | uninformed | 30/60 (50%) | 2356 | 2277 | 0.8 |
| Depth-first search | uninformed | 30/60 (50%) | 2302 | 35 | 0.9 |
| Greedy best-first search | informed | 31/60 (52%) | 36 | 200 | 7.2 |
| Beam search (width 3) | informed | 26/60 (43%) | 10 | 29 | 6.5 |
| Hill climbing (8 restarts) | local | 0/60 (0%) | 31 | 1 | 6.3 |

Per-question-type breakdowns are in `eval/results/search-comparison.md`.

What the tables say, honestly:

- **Informed search does the same job with far less work.** Best-first finds as many answers as
  BFS while expanding about 10× fewer nodes on one document and about 65× fewer on 18.
- **Uninformed search is only as accurate as it is because it is exhaustive.** When too few
  passages pass the keyword goal test, BFS/DFS have already expanded the whole tree, and they
  return the closest misses. That exhaustive scan is what costs 2,356 nodes.
- **BFS vs DFS is the textbook memory trade.** Same answers, same work, but BFS holds a whole
  level in its frontier (2,277 nodes) while DFS holds one branch (35).
- **Beam search is faster but incomplete.** Keeping only 3 nodes per level sometimes prunes the
  branch holding the answer (26 vs 31 found).
- **Hill climbing gets stuck on local maxima.** Neighbours are only the passages just before and
  after, so a random start rarely climbs to the right page. That is the lesson, not a bug.
- **Wall-clock time favours BFS/DFS on this hardware.** The informed algorithms pay ~6 ms to embed
  the question; 2,000 keyword checks cost less than that. Nodes expanded is the hardware-
  independent measure of work. End to end, the LLM call (~1–2 s) dominates either way.
- **Multi-hop questions are the weak spot for every algorithm** (0–1 of 12): they need two
  passages from different places in the same top 5.
- The heuristic weights meaning and keywords equally (0.5/0.5). Weights 0.3–0.7 were also tried on
  this benchmark and landed within one question of each other; pure meaning (1.0) found only 14/60
  on 18 documents, which is why keywords are in the heuristic.

### Earlier RAG baseline (eval only, not in the app)

Before the search-algorithm design, the project ranked passages with dense (BGE + FAISS), BM25,
Reciprocal Rank Fusion and a cross-encoder reranker. That code and its committed results remain
for comparison (`make eval-ablation`, `eval/results/retrieval-*.json`, `chunk-sweep.md`,
`abstention-calibration.md`) but the app no longer uses any of it. Its best arm (hybrid + rerank)
had Recall@5 0.567 over 18 papers; best-first search reaches 0.517 (31/60) with no reranker.

## Features

| Feature | Status | Where |
|---|---|---|
| Notebook UI: ChatGPT-style chat with typed replies, black-and-white design, collapsible Sources and Guide columns, drop-anywhere upload, light + dark | Done | `web/` |
| Documents as a search tree (notebook → document → 10-page section → page → passage), per selection of sources | Done | `app/search/tree.py`, `DemoService.tree(sources)` |
| BFS, DFS, greedy best-first, beam search, hill climbing; nodes expanded, max frontier, ms, search trace | Done | `app/search/algorithms.py` |
| Algorithm picker grouped by family; Compare-all-five mode (search only) | Done | `web/src/components/GuidePanel.tsx`, `CompareTable.tsx` |
| Answers with per-claim citations; "not found" shows the model's own labelled answer instead of refusing | Done | `app/generation/`, `ChatTurn.tsx` |
| Search costs line + expandable search path and passages per answer | Done | `SearchStats.tsx`, `Evidence.tsx` |
| Per-source guide: summary + 4 LLM-written case-study questions (+ fixed off-topic one) | Done | `app/generation/guide.py`, `api/notebook.py` |
| "Write answers" off switch: search only, no API quota | Done | `DemoService.ask(generate=False)` |
| Algorithm comparison on the 60-question benchmark, shown in the Guide panel | Done | `eval/harness/search_compare.py`, `GET /api/meta` |
| PDF / DOCX / TXT / MD parsing with page numbers | Done | `app/ingestion/parsers.py` |
| OCR for scanned PDF pages and photos (OpenCV clean-up then Tesseract); uploads only | Done, **parked** (not part of current work) | `app/ingestion/ocr.py` |
| OCR clean-up ablation (CER/WER per step) | Harness done; results TBD (needs phone photos) | `eval/harness/ocr_ablation.py` |
| Recursive chunking (600 chars, 90 overlap) | Done | `app/ingestion/chunker.py` |
| Earlier RAG retrievers + eval (dense, BM25, RRF, rerank, gate calibration, chunk sweep) | Eval only | `app/retrieval/`, `eval/harness/` |

## Architecture

```
            ┌──────────────── ingestion (app/ingestion) ───────────────┐
 file ──▶ parse* ─▶ chunk (600/90) ──▶ embed (BGE) ──▶ chunks + vectors (in memory)
                                                         │
            ┌──────────── search (app/search) ───────────┘
 selected sources ──▶ SearchTree: notebook → document → section → page → passage
                      (parent vector = mean of children; parent keywords = union)
                                                         │
 question ──▶ run_search(algorithm):  BFS | DFS          (keyword goal test, no heuristic)
                                      best-first | beam  (h(n) = 1 − promise(n))
                                      hill climbing      (local, random restarts)
                                       ─▶ top 5 passages + nodes expanded / frontier / ms / trace
                                                         │
                                                         ▼
                 LLM: Groq gpt-oss-120b or Gemini (structured JSON: evidence, cited claims,
                      missing, general_answer)
                                                         │
                       app/generation/citations.py maps cited numbers ─▶ file + page + quote

 web/ (Next.js, browser) ──HTTP JSON──▶ api/main.py ─▶ api/notebook.py NotebookService
                                                         ├─ ui/service.py DemoService (search + answer)
                                                         └─ app/generation/guide.py (1 LLM call per upload)
 eval/harness/search_compare.py: 60 golden questions ─▶ same SearchTree + run_search ─▶ eval/results/

 * parse, for a scanned PDF page or a photo (uploads only), goes through app/ingestion/ocr.py
```

**Heuristic** (informed and local search): `promise(n) = 0.5·cos(question, n) + 0.5·keyword_match(question, n)`,
`h(n) = 1 − promise(n)`. `cos` uses the node's vector (a passage's BGE embedding, or the
normalised mean of its children's). `keyword_match` is the share of the question's keywords found
anywhere under n, each weighted by how rare it is (idf). It is computed lazily, only for nodes the
search reaches.

**Goal test** (uninformed search): a passage is a goal if it contains at least 60% of the
question's keywords (stopwords removed). BFS/DFS stop at k = 5 goals; with fewer, they return the
closest misses.

The app and the benchmark share one code path (`SearchTree` + `run_search`), so the Guide panel's
benchmark table describes the same algorithms the chat runs.

## Project structure

```
.
├── app/
│   ├── core/
│   │   ├── config.py          # all settings (env / .env), incl. chunking + top_k
│   │   └── corpus.py          # the 18 benchmark arXiv IDs -> titles
│   ├── ingestion/
│   │   ├── parsers.py         # PDF/DOCX/TXT/MD/PNG/JPG -> pages (OCR opt-in, uploads only)
│   │   ├── ocr.py             # OpenCV clean-up steps + Tesseract call (parked)
│   │   ├── chunker.py         # recursive character splitter with overlap
│   │   ├── embedder.py        # sentence-transformers BGE wrapper (normalised vectors)
│   │   ├── index_builder.py   # FAISS index (earlier RAG baseline, eval only)
│   │   └── pipeline.py        # parse -> chunk -> embed for one document
│   ├── search/
│   │   ├── tree.py            # SearchTree: nodes, vectors, keyword sets, idf, keyword_match
│   │   └── algorithms.py      # BFS, DFS, best-first, beam, hill climbing, Heuristic, run_search
│   ├── retrieval/             # earlier RAG baseline, used by the eval harness only
│   │   ├── base.py            # RetrievedChunk (also used by the app) + Retriever protocol
│   │   ├── chunk_store.py     # vector id -> chunk text/metadata
│   │   ├── dense.py / sparse.py / fusion.py / reranker.py
│   │   └── confidence.py      # abstention gate (calibration harness only)
│   └── generation/
│       ├── prompts.py         # system instruction + numbered sources
│       ├── schema.py          # ModelAnswer (evidence, claims, missing, general_answer) + Answer
│       ├── gemini.py          # Gemini client, timeouts, outage error
│       ├── groq.py            # Groq client (gpt-oss-120b): answers + guides over plain HTTP
│       ├── llm.py             # picks the provider from LLM_PROVIDER; model label for the UI
│       ├── guide.py           # per-upload summary + case-study questions (one LLM call)
│       └── citations.py       # resolve cited numbers to real passages; downgrade uncited claims
├── api/
│   ├── main.py                # FastAPI app: health, meta, sources (list/add/remove), query
│   ├── notebook.py            # NotebookService: sources + background guides over DemoService
│   └── schemas.py             # request/response models, DemoResult -> JSON, benchmark loader
├── ui/
│   └── service.py             # DemoService: corpus, uploads, trees per selection, ask()
├── web/                       # Next.js 16 + TypeScript + Tailwind v4 notebook UI
│   ├── src/app/               # layout.tsx (fonts), globals.css (colour tokens), page.tsx
│   ├── src/lib/api.ts         # typed fetch client; types mirror api/schemas.py
│   ├── src/lib/useTypewriter.ts # typed-out replies (presentational)
│   ├── src/components/        # Notebook, SourcesPanel, ChatTurn, SearchStats, CompareTable, Evidence, GuidePanel
│   └── README.md              # per-file table for the frontend
├── eval/
│   ├── golden_set/
│   │   ├── questions.jsonl    # 60 verified Q/A with verbatim supporting spans
│   │   ├── adversarial.jsonl  # 40 unanswerable questions (earlier abstention work)
│   │   └── README.md          # labelling + verification protocol
│   ├── ocr_set/               # phone photos + transcripts for the OCR ablation (parked)
│   ├── harness/
│   │   ├── search_compare.py  # `make eval-search`: the five algorithms on the 60 questions
│   │   ├── golden_set.py      # loader + span matching
│   │   ├── corpus_index.py    # EvalCorpus: ingest (cached), subset/empty; builds RAG retrievers
│   │   ├── metrics.py / runner.py / sweep.py / calibrate.py / adversarial.py  # RAG baseline evals
│   │   ├── ocr_ablation.py    # OCR clean-up ablation (parked)
│   │   └── validate_golden.py # checks every span really occurs on its page
│   └── results/               # committed results; search-comparison.md/.json is the headline
├── scripts/fetch_corpus.py    # downloads the 18 benchmark PDFs into data/papers/
├── tests/
│   ├── unit/                  # fast, no model downloads, no network (test_search.py, ...)
│   ├── integration/           # real models / corpus; skipped when unavailable
│   └── fixtures/
├── data/papers/               # benchmark PDFs (gitignored, re-downloadable)
├── .github/workflows/ci.yml   # python: ruff, mypy, golden schema, pytest+cov; web: lint, build
├── Makefile
├── pyproject.toml / uv.lock
└── .env.example
```

## Layer breakdown

| Layer | Responsibility | Key types / functions |
|---|---|---|
| `app/core` | Configuration and the benchmark corpus list | `Settings`, `settings`, `CORPUS` |
| `app/ingestion` | Turn files into embedded chunks | `parse_document(path, ocr=False)`, `chunk_pages`, `Embedder`, `ingest_document(..., pages=None)` |
| `app/search/tree.py` | Build the tree; parent vectors (normalised mean) and keyword sets (union); idf | `SearchTree(passages, vectors)`, `Node`, `keyword_match`, `SECTION_PAGES = 10` |
| `app/search/algorithms.py` | The five searches and their costs | `breadth_first`, `depth_first`, `greedy_best_first`, `beam_search`, `hill_climbing`, `Heuristic`, `run_search`, `SearchResult`, `ALGORITHMS`, `GOAL_COVERAGE = 0.6`, `BEAM_WIDTH = 3`, `RESTARTS = 8` |
| `app/generation` | Cited answers from the configured LLM, citation checks, per-upload guides | `generate_answer`, `assemble`, `Answer`, `ModelAnswer`, `GroqClient`, `GeminiClient`, `SourceGuide` |
| `app/retrieval` | Earlier RAG retrievers, used only by the eval harness (`RetrievedChunk` is also the app's passage type) | `DenseRetriever`, `SparseRetriever`, `HybridRetriever`, `RerankingRetriever`, `ConfidenceGate` |
| `eval/harness` | Measure the algorithms (`search_compare.py`) and the earlier retrievers; `EvalCorpus` also holds the notebook's chunks | `compare`, `to_markdown`, `load_corpus`, `EvalCorpus.empty/subset` |
| `ui/service.py` | Hold the corpus, add/remove documents, cache a tree per selection, search then answer | `DemoService.ask(question, algorithm, generate, sources) -> DemoResult`, `tree`, `add_document`, `remove_document`, `NoSourcesError` |
| `api/notebook.py` | Sources in upload order, guides written on a background thread, case studies per source | `NotebookService`, `SourceInfo.case_studies`, `OFF_TOPIC_QUESTION` |
| `api/main.py` | HTTP wrapper; validates algorithm, file type and size (20 MB) | `create_app(notebook=None)`, `app` |
| `api/schemas.py` | Turn results into JSON the frontend only has to draw | `QueryRequest`, `QueryResponse`, `SearchOut`, `MetaResponse`, `to_response`, `load_benchmark` |
| `web/` | Draw the notebook. No search or answer logic | `Notebook`, `ChatTurn`, `SearchStats`, `CompareTable`, `GuidePanel` (see `web/README.md`) |

## Request flow

**Notebook** (`make api` + `make web`):

1. The API starts with an empty notebook: `NotebookService(DemoService(EvalCorpus.empty()))`.
   The embedding model loads lazily on the first upload (~10 s once).
2. **Add source:** `POST /api/sources` (multipart `file`): parsed once, then
   `DemoService.add_document` chunks (600/90) and embeds it and appends it under a lock, dropping
   cached trees. The response returns at once with `guide_status: "pending"`.
3. **Guide:** on a background thread, the LLM reads the start of the document and returns a
   summary plus fact / comparison / multi-hop / not-in-document questions. The browser polls
   `GET /api/sources` every 2 s. If the LLM is down, the guide is `failed` and the source still works.
4. **Ask:** `POST /api/query {question, algorithm, generate, sources}`.
   - `DemoService.tree(sources)` builds (and caches) the search tree over *only* the selected files.
   - `run_search(algorithm, ...)` returns the top 5 passages plus nodes expanded, max frontier,
     ms, goals found (BFS/DFS) and the first 12 nodes expanded.
   - The LLM returns JSON: `evidence` (`found | partial | not_found`), cited `claims`, `missing`,
     and `general_answer` (its own answer, only when the passages fall short). `citations.py`
     resolves cited numbers to real passages and removes uncited claims (downgrading `found` to
     `partial`, or to `not_found` if nothing is left).
   - An LLM outage or malformed reply (413/429/503/timeout/bad JSON) is `error`; the search
     results are still shown.
5. **Compare mode** (browser): runs the other four algorithms with `generate=false`, one after
   another so their timings do not compete, then the chosen one with the LLM; one LLM call total.
6. The browser draws the reply typed out, with superscript citations, the general-knowledge part
   under its own label, the search-cost line, the comparison table and the search path.

Statuses: `found`, `partial`, `not_found`, `search_only` (LLM switched off), `error`.

**Benchmark** (`make eval-search`): `load_corpus()` ingests `data/papers/*.pdf` (cached in
`eval/.cache/`, OCR off), builds a `SearchTree` per paper and one over all 18, runs every
algorithm on the 60 golden questions, and writes `eval/results/search-comparison.md` / `.json`.
`GET /api/meta` serves the JSON to the Guide panel.

## Key data models

- `Node` (`app/search/tree.py`): `id, kind (notebook|document|section|page|passage), label, depth,
  children, passage` (index into `SearchTree.passages`, passage nodes only).
- `SearchTree`: `nodes`, `passages`, `vectors` (one per node), `keywords` (per passage),
  `node_keywords` (per node), `idf`, `passage_nodes` (reading order, for hill climbing).
- `SearchResult` (`app/search/algorithms.py`): `algorithm, hits ((passage index, score), ...),
  nodes_expanded, max_frontier, seconds, goals_found (BFS/DFS only), trace`.
- `ModelAnswer` (LLM output): `evidence, claims[{text, source_ids}], missing, general_answer`.
- `Answer`: `evidence, claims → Citation(source_filename, page_number, chunk_index, quote), missing,
  general_answer, dropped_source_ids`.
- `DemoResult` (`ui/service.py`): `question, algorithm, search, retrieved, answer | None,
  error | None, seconds`, plus `status`.
- `GoldenQuestion`: id, question, type (`factual | numeric | comparative | multi_hop`), relevance
  (`any | all`), spans of `(source pdf, page, verbatim quote)`.
- `SourceGuide`: `summary, fact_question, comparison_question, multi_hop_question,
  not_in_document_question`. LLM suggestions, **not** verified labels: never used for a metric.
- `QueryResponse` / `SourceOut` / `MetaResponse` (`api/schemas.py`): the JSON the frontend draws.

## External services and data

| Service | Used for | Cost |
|---|---|---|
| **Groq** (`openai/gpt-oss-120b`, reasoning effort low): default | cited answers (1 call per question) and source guides (1 call per upload) | free tier: ~1,000 requests/day, **8,000 tokens/min**. A question costs ~2k tokens, so ~3–4 questions a minute |
| Google Gemini (`gemini-3.6-flash`): `LLM_PROVIDER=gemini` | same | free tier: **20 requests/day** |
| Hugging Face Hub | one-time download of `BAAI/bge-small-en-v1.5` (and the cross-encoder for the baseline eval) | free |
| arXiv | one-time download of the 18 benchmark PDFs (`make corpus`) | free |

No database. Everything runs in memory on a laptop. Uploaded sources and guides are gone when the
API restarts.

| Endpoint | Method | Purpose |
|---|---|---|
| `/api/health` | GET | liveness, source and chunk counts |
| `/api/meta` | GET | model name, algorithms (`key, label, family`), max upload size, benchmark rows |
| `/api/sources` | GET | sources in upload order with guide status, summary, case studies |
| `/api/sources` | POST | multipart `file` (.pdf/.docx/.txt/.md/.png/.jpg/.jpeg, ≤20 MB) → `SourceOut` |
| `/api/sources/{filename}` | DELETE | remove a source (204; 404 if unknown) |
| `/api/query` | POST | `{question, algorithm="best_first", generate=true, sources=[...]}` → `QueryResponse` (status, claims, sources, missing, general_answer, search costs, passages); 422 for an unknown algorithm or no selected source |

## Design system

Chat-first and black-and-white only: white page (near-black in dark mode), greys, Inter, hairline
borders; status shown by icons, weight and labels, never colour. Replies are typed out client-side
(`web/src/lib/useTypewriter.ts`). Colour tokens are CSS variables in `web/src/app/globals.css`
(`--bg`, `--surface`, `--ink`, `--muted`, `--faint`, `--line`, `--accent`, `--accent-soft`,
`--good`, `--warn`, `--bad`) exposed to Tailwind as `bg-bg`, `text-muted`, etc. Details in
`web/README.md`.

## Dependencies

Runtime: `sentence-transformers` (brings `numpy`), `pymupdf`, `python-docx`, `opencv-python-headless` and
`pytesseract` (OCR), `google-genai`, `httpx` (Groq calls), `pydantic-settings`, `structlog`,
`fastapi`, `uvicorn`, `python-multipart`; `faiss-cpu` and `rank-bm25` for the earlier RAG baseline
eval. Frontend (`web/package.json`): `next` 16, `react` 19, `tailwindcss` 4, `typescript`,
`eslint`, `lucide-react`. Dev: `pytest`, `pytest-asyncio`, `pytest-cov`, `ruff`, `mypy`. Managed
with `uv` (Python 3.11) and `npm` (Node 22+).

**System dependency: Tesseract**, only for scanned PDFs and photos (`brew install tesseract`).
Without it, text uploads work; OCR tests skip themselves.

## Configuration

Copy `.env.example` to `.env` and set `GROQ_API_KEY` (or `GROQ_KEY`). `LLM_PROVIDER` picks the
LLM (`groq`, the default, or `gemini`, which needs `GEMINI_API_KEY`). The API keys are the only
secrets; `.env` is gitignored. Other settings (chunk size/overlap, `top_k` = 5 passages, model
names, Groq budget knobs) have defaults in `app/core/config.py` and can be overridden by an
environment variable of the same name in upper case. The search constants (`GOAL_COVERAGE`,
`MEANING_WEIGHT`, `BEAM_WIDTH`, `RESTARTS`, `SECTION_PAGES`) are plain constants in
`app/search/`, fixed before measuring.

Frontend: `NEXT_PUBLIC_API_URL` (default `http://localhost:8000`). Public by design; never a secret.

## Running it

```bash
uv sync                 # install Python deps
make api                # notebook API at http://localhost:8000 (docs at /docs)
make web                # notebook UI at http://localhost:3000 (second terminal)

make corpus             # download the 18 benchmark PDFs (once; needed for the evals)
make eval-search        # the five algorithms on the 60 questions (no API calls)
make test               # unit + integration tests, 70% coverage gate
make eval-ablation      # earlier RAG baseline: six retrievers
```

**Demo tip:** on Groq the binding limit is 8,000 tokens a minute, so ask at a talking pace (3–4
questions a minute); a 429 shows as an error, never as "not found", and clears within a minute.
Compare mode costs one LLM call, like a normal question. Upload demo files before presenting and
keep `make api` running: a restart clears them.
