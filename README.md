# Grounded Notebook — Applications of AI Project

**A NotebookLM-style, RAG-based document search app.** Upload PDFs, Word files, notes or photos
of pages, tick which sources to use, pick a retrieval strategy and chat. Every fact in an answer
comes **only from your documents**, with each claim cited to a file, page and passage. The model
never brings in outside facts, but it does **reason** over what it finds: it follows the
conversation ("so what percentage is that?"), and it adds up, compares and computes percentages
from cited numbers, showing the working.

**Understanding the question first.** Before retrieving, one small LLM call rewrites a follow-up
into a complete question using the conversation so far, and splits it into up to 3 searches, one
per fact the answer needs (e.g. "research work credits" and "total credits of the programme").
The chosen strategy runs every search and the results are merged (up to 8 passages). The plan
is reused when Compare mode asks the same question with each strategy.

The retrieval strategies are grouped into three categories, so they can be compared the way the
AI syllabus compares search strategies:

| Category | Strategy | How it ranks passages |
|---|---|---|
| **Uninformed** | Keyword search (BM25) | matches the question's words literally; knows nothing about meaning |
| **Informed** | Semantic search (BGE embeddings + FAISS) | compares meanings, so a paraphrase still matches |
| **Informed + reranked** (default) | Hybrid + reranker | keyword and semantic lists fused (Reciprocal Rank Fusion), then re-scored by a cross-encoder that reads question and passage together |

**What happens when a strategy misses.** The LLM first answers from the strategy's top 5
passages. If they don't answer the question, it is asked again with the **whole document** (up to
~8k characters). For a longer document it gets the **full pages** the first passages came from
(runs of consecutive pages ranked by how many of the passages they hold, each with a page either
side, because tables run across page breaks), then the best-ranked passages ("small-to-big"
retrieval). The answer still comes
only from the document, but it costs a second, larger LLM call, so a strategy that retrieves badly
is visibly **slower**. If the whole document doesn't say either, the reply is *"Your document
doesn't say this, even after reading the whole document"*.

**Comparing speed.** Every reply shows the time for each step (retrieve, answer from passages,
whole-document read) and the total. *Compare all three* runs the same question through each
strategy in turn and shows the timings side by side. Rate-limit waits (Groq's free tier) are
reported separately and never counted.

**Tables.** Plain PDF text extraction reads a table cell by cell, so values lose their columns.
Uploads are parsed with table detection: each ruled table row becomes one line like
`Module: III; Topics: Hacks and heuristics; Lecture hours: 6`, and a short caption just above the
table is repeated on every row (`Semester: II | … Total Credits; Credit: 24`), so a row still says
which table it belongs to when chunking separates it from the heading. Word tables (previously dropped
entirely) are handled the same way. Scanned pages and photos are read by OCR.

**Charts and graphs.** The text layer says nothing about a chart. Uploads find the figures in a
file (pictures and vector-drawn charts in PDFs, pictures in Word files, a photo itself; logos,
page scans and real ruled tables are skipped) and send each to a vision model,
`qwen/qwen3.8-27b` on Groq, which returns its type, title, axes and every data point. That
becomes a passage (`Figure on page 2 (line chart): … Accuracy (%): Epoch 1 = ≈62; …`) that is
searched and cited like text. Values printed on the chart are copied; values read off the axis
are marked ≈; unreadable ones are left out. If the vision call fails, Tesseract reads the
figure's printed text instead. Up to 15 figures per file (~2k tokens each, a separate quota).
Answers can in turn **draw charts**: a `chart` block is a table the UI draws as a bar, line or
pie chart, but only if every number in it is in the passages it cites or comes from the
calculator; otherwise it is shown as a table. Asked about a plot, the answer redraws it (one chart
per panel); a table whose only sources are readings of a chart is drawn as that chart too, and a
block holding several tables is split. On the owner's FactIndic paper (Fig. 1, two panels, no
printed values) the redrawn recall and precision lines matched the figure to within ~0.005,
except two precision estimates ~0.015 low (shown as ≈ estimates). Tested 2026-11-29 on two generated charts (a bar
chart with printed values and a two-series line chart without): every value read correctly.
Not yet measured on real scanned or dense figures.

**Nothing is trained or fine-tuned.** The embedding model, the cross-encoder and the LLM are used
as-is. The 18 ML papers in `data/papers/` are not training data: they are the **benchmark** the
strategies are measured on (60 hand-verified questions, below). The app never shows them.

## How we know it works: measured on 18 ML papers (60 human-verified questions, 600/90 chunking)

Retrieval only (`make eval-ablation`): does the strategy's top 5 contain the verified answer text?
The three app strategies are in bold; the other arms are kept for comparison.

| Retriever | Category | R@1 | **R@5** | R@10 | MRR@10 | nDCG@10 | Multi-hop R@5 |
|---|---|---|---|---|---|---|---|
| **sparse (BM25)** | uninformed | 0.250 | **0.483** | 0.600 | 0.351 | 0.455 | 0.083 |
| **dense (BGE + FAISS)** | informed | 0.150 | **0.317** | 0.417 | 0.228 | 0.315 | 0.000 |
| hybrid (RRF) | — | 0.167 | 0.450 | 0.583 | 0.290 | 0.408 | 0.083 |
| dense + rerank | — | 0.300 | 0.467 | 0.517 | 0.364 | 0.463 | 0.083 |
| sparse + rerank | — | 0.317 | 0.567 | 0.683 | 0.416 | 0.523 | 0.167 |
| **hybrid + rerank** | informed + reranked | 0.317 | **0.567** | 0.650 | 0.416 | **0.539** | 0.167 |

What the table says, honestly:

- **The reranked strategy is the best**: its top 5 hold the answer for 57% of questions.
- **On these papers, keyword search beats semantic search** (48% vs 32%). The benchmark
  questions reuse the papers' exact terms (model names, numbers), which is where literal matching
  is strongest and a small 384-dimension embedding blurs. On paraphrased questions semantic search
  does better; the live GAN-paper test below is one example.
- **A miss is not a failure for the user any more, just slower**: the whole-document read
  recovers it. A miss costs a second LLM call.
- **Multi-hop questions are the weak spot (≤17%)**: they need two passages from different places
  in the same top 5. The whole-document fallback is what rescues them.
- Chunking (600 characters, 90 overlap) was chosen by `make eval-sweep`
  (`eval/results/chunk-sweep.md`).

End-to-end timings with the LLM have not been benchmarked over the 60 questions (that would cost
~200 rate-limited LLM calls). **TBD.** **On the owner's real 508-page syllabus booklet** (2026-11-29): "How many credits does research
work carry?" → 1 (Undergraduate Research, CSET306); follow-up "So what percentage is it out of
total credits?" → the eight semester totals read from pp. 6–8 (17, 24, 25, 25, 26, 19, 12, 12),
summed by the calculator to 160, 1/160 = 0.63%. Getting there needed table captions on every row,
the full-page second pass and the calculator (the model alone had summed to 150).

A second live example: a mock four-year programme booklet (8 semester tables, research-work
courses in 4 semesters, **no grand total stated**). Q1 "How many credits does research work carry
in total?" → 20 (2 + 2 + 6 + 10), cited. Follow-up "So what percentage is it out of total
credits?" → understood as a complete question, semester totals summed to 125, 20 / 125 = 16%,
correct with every strategy; keyword search needed the whole-document read (2.9 s strategy time),
semantic search answered from its passages (1.9 s). One live example (GAN paper, *"When generated samples
become indistinguishable from real data, what does the discriminator output?"*, Groq
gpt-oss-120b, 2026-11-28): keyword search missed in its top 5 and answered after the
whole-document read in 1.6 s total; semantic search and hybrid + reranker answered from their
passages in 0.8 s. A single question is an illustration, not a measurement.

## Features

| Feature | Status | Where |
|---|---|---|
| Notebook UI: ChatGPT-style chat with typed replies, black-and-white design, collapsible Sources column, settings menu inside the message box, floating summary card, drop-anywhere upload, soft-brutalist design (black and white at rest, colour on interaction) with GSAP motion | Done | `web/` |
| Three retrieval strategies in three categories (uninformed / informed / informed + reranked), per selection of sources | Done | `ui/service.py` `STRATEGIES`, `DemoService.retriever` |
| Answers only from the document, each claim cited; no general-knowledge answers | Done | `app/generation/prompts.py`, `schema.py`, `citations.py` |
| Conversation memory (last 3 turns) and query planning: follow-ups rewritten, up to 3 searches per question, merged | Done | `app/generation/planner.py`, `DemoService._plan`, `_retrieve` |
| Reasoning over sources: sums, comparisons, percentages, with working and citations | Done | `app/generation/prompts.py` rule 2 |
| Second pass when the top passages miss: whole document (≤8k chars), or for long files the full pages of the first passages (best runs of consecutive pages + neighbours), then best-ranked passages | Done | `DemoService.ask`, `document_passages`, `_pages_to_read` |
| Chat-style answer formatting: each claim has a `kind` (paragraph, heading, bullet, numbered, table, chart) and may use **bold**, *italic* and `code`; the UI renders real lists, headings and tables, typed out, with citations per block | Done | `ModelClaim.kind`, `prompts.py` rule 7, `web/src/components/AnswerBody.tsx` |
| Calculator tool: the model writes named expressions, the app computes them exactly (`ast`, + - * / only) and fills `{name}` into the answer; working shown under the answer | Done | `app/generation/calculator.py`, `ModelAnswer.calculations` |
| Citation bubble: clicking a footnote number opens the full quoted passage next to it | Done | `web/src/components/CitationBubble.tsx` |
| Step timings per answer (retrieve / answer / whole-document read / total); rate-limit waits shown apart | Done | `DemoResult`, `web/src/components/Steps.tsx` |
| Compare all three strategies on one question | Done | `web/src/components/CompareTable.tsx`, `Notebook.tsx` |
| Table-aware parsing for uploads: ruled PDF tables and Word tables become labelled rows, each prefixed with the table's caption | Done | `app/ingestion/parsers.py` `table_rows(rows, caption)` |
| OCR for scanned PDF pages and photos (OpenCV clean-up then Tesseract); uploads only | Done | `app/ingestion/ocr.py` |
| Chart and diagram reading for uploads: figures found in PDFs/Word/photos, read by a vision model (Groq `qwen/qwen3.8-27b`) into cited passages; estimates marked ≈; Tesseract fallback | Done | `app/ingestion/figures.py`, `app/generation/vision.py` |
| Answer charts: bar, line or pie drawn from a `chart` block, only when every number is in the cited passages or the calculator (else shown as a table); hover for values, "Table" toggle | Done | `app/generation/charts.py`, `citations.chart_or_table`, `web/src/components/AnswerChart.tsx` |
| OCR clean-up ablation (CER/WER per step) | Harness done; results TBD (needs phone photos) | `eval/harness/ocr_ablation.py` |
| Per-source guide: summary (shown in the floating summary card) + 4 LLM-written case-study questions (returned by the API, not shown in the UI since 2026-11-28) | Done | `app/generation/guide.py`, `api/notebook.py` |
| Upload progress bar: bytes sent, then real server progress (page N of M, OCR, model loading, passages indexed) | Done | `app/ingestion` `progress` callbacks, `GET /api/uploads/{id}`, `web/src/components/UploadProgress.tsx` |
| "Write answers" off switch: retrieval only, no API quota | Done | `DemoService.ask(generate=False)` |
| Retrieval benchmark (Recall@k, MRR, nDCG, per type) and six-arm ablation; returned by `GET /api/meta` (no longer shown in the UI) | Done | `eval/harness/`, `GET /api/meta` |
| Chunk size / overlap sweep | Done | `eval/harness/sweep.py` |
| Abstention gate + threshold calibration | Eval only (the app no longer refuses) | `app/retrieval/confidence.py`, `eval/harness/calibrate.py` |

## Architecture

```
            ┌──────────────── ingestion (app/ingestion) ────────────────┐
 file ──▶ parse* ─▶ chunk (600/90) ──▶ embed (BGE) ──▶ FAISS + BM25 index (per selected sources)
                                                   │
            ┌──────────── retrieval (app/retrieval) ┘
 question + last 3 turns ──▶ planner (1 small LLM call, cached): complete question + 1-3 searches
                                                   │
 each search ──▶ strategy:  uninformed  = BM25 top 5
                         informed    = dense (FAISS) top 5
                         reranked    = dense top 20 + BM25 top 20 ─▶ RRF ─▶ cross-encoder ─▶ top 5
                       ─▶ merged round-robin, no duplicates, ≤8 passages
                                                   │
                                                   ▼
             LLM (Groq gpt-oss-120b or Gemini): answer from the passages (+ conversation as
             context only), reasoning allowed, every number cited; evidence = found | partial | not_found
                                                   │
                         found ──▶ done            │ partial / not_found
                                                   ▼
             LLM again with the WHOLE document (≤8k chars; longer = full pages of the first
             passages + neighbours, then hybrid-ranked passages, in reading order)
                                                   │
             calculator: model's named expressions ──▶ exact values filled into the claims
                                                   │
                       app/generation/citations.py maps cited numbers ─▶ file + page + quote

 web/ (Next.js) ──HTTP JSON──▶ api/main.py ─▶ api/notebook.py NotebookService
                                                ├─ ui/service.py DemoService (everything above)
                                                └─ app/generation/guide.py (1 LLM call per upload)
 eval/harness: golden questions ─▶ same retrievers ─▶ Recall@k / MRR / nDCG ─▶ eval/results/

 * parse, for uploads: ruled tables ─▶ "column: value; ..." rows; scanned pages/photos ─▶ OCR;
   charts/diagrams ─▶ vision model (Groq qwen3.8-27b) ─▶ "Figure on page N (...)" passages
```

Layers talk only through small interfaces: every retriever implements
`Retriever.retrieve(query, k) -> list[RetrievedChunk]` (`app/retrieval/base.py`), and every LLM
client implements `StructuredClient.generate(prompt) -> ModelAnswer`.

## Project structure

```
.
├── app/
│   ├── core/
│   │   ├── config.py          # all settings (env / .env): chunking, top_k, fallback budget, waits
│   │   └── corpus.py          # the 18 benchmark arXiv IDs -> titles
│   ├── ingestion/
│   │   ├── parsers.py         # PDF/DOCX/TXT/MD/PNG/JPG -> pages; tables + OCR opt-in (uploads)
│   │   ├── ocr.py             # OpenCV clean-up steps + Tesseract call
│   │   ├── figures.py         # find charts/diagrams (PDF pictures + vector clusters, Word pictures, photos) as PNGs
│   │   ├── chunker.py         # recursive character splitter with overlap
│   │   ├── embedder.py        # sentence-transformers BGE wrapper (normalised vectors)
│   │   ├── index_builder.py   # FAISS IndexFlatIP build / save / load / search
│   │   └── pipeline.py        # parse -> chunk -> embed for one document
│   ├── retrieval/
│   │   ├── base.py            # RetrievedChunk + Retriever protocol
│   │   ├── chunk_store.py     # vector id -> chunk text/metadata
│   │   ├── dense.py           # FAISS retriever (informed)
│   │   ├── sparse.py          # BM25 retriever (uninformed)
│   │   ├── fusion.py          # Reciprocal Rank Fusion (HybridRetriever)
│   │   ├── reranker.py        # cross-encoder reranker
│   │   └── confidence.py      # abstention gate (calibration eval only)
│   └── generation/
│       ├── prompts.py         # system instruction (sources only, reasoning allowed) + numbered sources + history
│       ├── planner.py         # QueryPlan: follow-up -> complete question + 1-3 searches; history formatting
│       ├── schema.py          # ModelAnswer (evidence, claims, missing) + Answer/Claim/Citation
│       ├── gemini.py          # Gemini client; GenerationUnavailableError (status, retry_after)
│       ├── groq.py            # Groq client (gpt-oss-120b): answers, plans, guides; reads retry-after
│       ├── llm.py             # picks the provider from LLM_PROVIDER; model label for the UI
│       ├── guide.py           # per-upload summary + case-study questions (one LLM call)
│       ├── calculator.py      # the model's named arithmetic expressions, evaluated exactly (ast, no eval)
│       ├── vision.py          # read a figure with the vision model -> FigureReading -> passage; OCR fallback
│       ├── charts.py          # chart blocks: parse the table, check every number is in the cited passages
│       └── citations.py       # resolve cited numbers; drop uncited claims; strip model markers; fill in calculations; chart or table
├── api/
│   ├── main.py                # FastAPI app: health, meta, sources (list/add/remove), query
│   ├── notebook.py            # NotebookService: sources + background guides over DemoService
│   └── schemas.py             # request/response models, DemoResult -> JSON, benchmark loader
├── ui/
│   └── service.py             # DemoService: strategies, retrievers, ask() with fallback + timings
├── web/                       # Next.js 16 + TypeScript + Tailwind v4 notebook UI
│   ├── src/app/               # layout.tsx (fonts), globals.css (colour tokens), page.tsx
│   ├── src/lib/api.ts         # typed fetch client; types mirror api/schemas.py
│   ├── src/lib/useTypewriter.ts # typed-out replies (presentational)
│   ├── src/lib/motion.ts      # GSAP set-up (SplitText, DrawSVG, ScrambleText, Flip; usePress, stamp, drawIn, scramble, exit, POP colours; reduced motion)
│   ├── src/components/        # Notebook, SourcesPanel, UploadProgress, ChatTurn, CitationBubble, Steps, CompareTable, Evidence, SettingsMenu, SummaryCard, Welcome, Backdrop, Marquee, CountUp, AnswerBody
│   └── README.md              # per-file table for the frontend
├── eval/
│   ├── golden_set/            # questions.jsonl (60 verified), adversarial.jsonl (40), README.md
│   ├── ocr_set/               # phone photos + transcripts for the OCR ablation
│   ├── harness/               # golden_set, metrics, corpus_index (EvalCorpus), runner, sweep,
│   │                          # calibrate, adversarial, ocr_ablation, validate_golden
│   └── results/               # committed JSON / markdown results
├── scripts/fetch_corpus.py    # downloads the 18 benchmark PDFs into data/papers/
├── report/                   # IEEE-format project report: main.tex (IEEEtran) + compiled main.pdf; `tectonic -X compile report/main.tex`
├── tests/
│   ├── unit/                  # fast, no model downloads, no network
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
| `app/ingestion` | Turn files into embedded chunks; tables as labelled rows; OCR; figures found for the vision model; upload progress callbacks | `parse_document(path, ocr=False, tables=False, progress=..., figures=None)`, `FigureReader`, `Figure`, `pdf_figures`, `docx_figures`, `read_figures`, `Progress`, `table_rows`, `chunk_pages`, `Embedder.loaded`, `ingest_document(..., pages=None, progress=None)` |
| `app/retrieval` | Rank passages for a question | `SparseRetriever`, `DenseRetriever`, `HybridRetriever`, `RerankingRetriever`, `Reranker` |
| `app/generation` | Query planning, cited answers from the configured LLM, citation checks, per-upload guides | `QueryPlan`, `build_plan_prompt`, `planner_client`, `generate_answer(..., history)`, `assemble`, `Answer`, `ModelAnswer`, `Exchange`, `GroqClient`, `GeminiClient`, `GenerationUnavailableError`, `SourceGuide`, `VisionFigureReader`, `GroqVisionClient`, `FigureReading`, `figure_passage`, `chart_data`, `is_grounded` |
| `eval/harness` | Measure retrieval, sweep chunking, calibrate the (eval-only) gate, OCR ablation; `EvalCorpus` also holds the notebook's chunks | `load_corpus`, `EvalCorpus.empty/subset/build_retriever(strategy, embedder=...)`, `run`, `sweep` |
| `ui/service.py` | The three strategies; retrievers per (strategy, selected sources); plan → retrieve (every search, merged) → answer → whole-document fallback; step timings; rate-limit waits outside the timings | `STRATEGIES`, `DemoService.ask(question, strategy, generate, sources, history) -> DemoResult`, `_plan` (cached), `_retrieve`, `document_passages`, `Fallback`, `add_document`, `remove_document` |
| `api/notebook.py` | Sources in upload order, guides written on a background thread, case studies per source | `NotebookService`, `SourceInfo.case_studies`, `OFF_TOPIC_QUESTION` |
| `api/main.py` | HTTP wrapper; validates strategy, file type and size (20 MB); tracks upload progress | `create_app(notebook=None)`, `app`, `UploadTracker`, `UploadProgressOut` |
| `api/schemas.py` | Turn results into JSON the frontend only has to draw | `QueryRequest`, `QueryResponse`, `FallbackOut`, `MetaResponse`, `to_response`, `load_benchmark` |
| `web/` | Draw the notebook. No retrieval or answer logic | `Notebook`, `ChatTurn`, `SettingsMenu`, `SummaryCard`, `Steps`, `CompareTable` (see `web/README.md`) |

## Request flow

**Notebook** (`make api` + `make web`):

1. The API starts with an empty notebook: `NotebookService(DemoService(EvalCorpus.empty()))`.
2. **Add source:** `POST /api/sources?upload_id=…` (multipart `file`): parsed once with OCR,
   table detection and figure reading on (`parse_document(path, ocr=True, tables=True,
   figures=VisionFigureReader())`; each figure's reading is added as a passage right after its
   page; up to 15 figures, a 429 with a short `retry-after` is waited out), chunked (600/90) and
   embedded in batches of 32. Every step calls `progress(stage, done, total)` (`reading` per page,
   `ocr` per scanned page, `figures` per chart read, `loading_models` on a cold embedder, `indexing` per batch, `finishing`
   while the reranker loads); the API keeps the latest value per `upload_id` in an
   `UploadTracker`, and the browser polls `GET /api/uploads/{upload_id}` every 350 ms while the
   POST is open. The bar is 10% bytes sent (XHR upload events), 30% reading, 15% charts, 45%
   indexing.
   The first upload also loads the cross-encoder (~10 s once), so the first reranked question does
   not count model loading as retrieval time. The response returns with `guide_status: "pending"`.
3. **Guide:** on a background thread, the LLM reads the start of the document (16k characters on
   Groq) and returns a summary plus fact / comparison / multi-hop / not-in-document questions.
   This call uses a large share of Groq's per-minute token budget, so the first question right
   after an upload may wait for the rate limit.
4. **Ask:** `POST /api/query {question, strategy, generate, sources, history}`; the browser sends
   the last 3 answered turns as `history`:
   - **Plan** (`plan_seconds`): the planner LLM call returns `standalone_question` and
     `search_queries` (1-3). Cached per (question, history), so Compare mode plans once
     (`plan_cached`). If planning fails, the question as typed is the only search. Skipped when
     answer writing is off.
   - `DemoService.retriever(strategy, sources)` builds (and caches) the index over only the
     selected files; every search keeps its top 5 and the lists are merged round-robin without
     duplicates, up to 8 passages (`retrieval_seconds`).
   - The LLM answers the complete question from them (`answer_seconds`), with the conversation as
     context only, allowed to compute from cited numbers, with `evidence` found / partial /
     not_found. `citations.py` maps cited numbers to real passages and removes uncited claims
     (downgrading found to partial, or to not_found if nothing is left). Each claim is a
     layout block (`kind`: paragraph, heading, bullet, numbered, table or chart) so the UI can
     show lists, tables, charts and sections; headings are the one kind that needs no citation,
     and a heading left with nothing under it is removed. A `chart` (a table plus `chart_type`
     bar/line/pie) is kept as a chart only if every number in it appears in its cited passages
     (half-up rounding allowed) or in the calculator's results; otherwise it becomes a table.
     A block with several tables is split into one block per table, and a table whose only
     sources are figure readings is redrawn as that figure's chart type (same check).
   - In the chat, the strategy, step timings, rewritten question, Compare table and retrieved
     passages sit in a "How this answer was found" panel under the answer, folded by default.
   - If evidence is not `found` and the document has passages the first call did not see, the LLM
     is asked again with `document_passages` (whole document up to 8k chars; for a long document,
     the full pages of the first passages: consecutive pages grouped into runs, runs ranked by
     how many first-pass passages they hold, each read with a page either side; then
     hybrid-ranked passages). The model's `calculations` (named arithmetic expressions)
     are evaluated by `app/generation/calculator.py` and their values filled into the claims
     wherever it wrote `{name}`. The better of the
     two answers is shown (`answered_from`: passages or document; `fallback.seconds`).
   - A Groq 429 is waited out (as long as `retry-after` says) and retried, while the question's
     total wait stays ≤90 s; the wait is returned as `waited_seconds` and excluded from all
     timings. `strategy_seconds` = retrieve + answer + whole-document read: the part that
     depends on the strategy, which Compare mode ranks. A longer or repeated outage is `error`
     (retrieval is still shown), or a `fallback.error` with the first answer kept.
5. **Compare mode** (browser): asks the same question with each of the three strategies, one after
   another, and shows a timing table (retrieve, answer, whole document, total, result).

Statuses: `found`, `partial`, `not_found`, `retrieval_only` (LLM switched off), `error`.

**Benchmark** (`make eval`, `make eval-ablation`): `load_corpus()` ingests `data/papers/*.pdf`
(cached in `eval/.cache/`) **with OCR and table detection off**, so neither can change the
measured numbers, builds the same retrievers, and scores them against the golden set.

## Key data models

- `RetrievedChunk`: `vector_id, text, score, page_number, chunk_index, source_filename`.
- `EvalCorpus`: `chunks`, `vectors`, `chunk_size`, `chunk_overlap`; `empty()`, `subset(filenames)`,
  `build_retriever(strategy, candidate_k=None, reranker=None, embedder=None)`.
- `Strategy` (`ui/service.py`): `key` (an eval strategy name), `label`, `family`
  (`uninformed | informed | reranked`), `family_label`, `blurb`.
- `ModelAnswer` (LLM output): `evidence, claims[{kind, text, source_ids, chart_type}], missing,
  calculations[{name, expression}]`. No field for the model's own knowledge.
- `Calculation` (`app/generation/calculator.py`): `name, expression, value | None, error`, `shown`.
- `Answer`: `evidence, claims (kind, text, chart_type) → Citation(source_filename, page_number, chunk_index, quote ≤800
  chars), missing, calculations, dropped_source_ids`.
- `DemoResult`: `question, strategy, retrieved, answer | None, error | None, retrieval_seconds,
  answer_seconds, fallback: Fallback | None, seconds, waited_seconds, standalone_question,
  search_queries, plan_seconds, plan_cached`, plus `status`, `answered_from`, `strategy_seconds`.
- `Exchange`: one earlier turn, `question, answer` (the conversation history).
- `QueryPlan` (planner output): `standalone_question, search_queries`.
- `Fallback`: `passages_read, total_passages, seconds, first_status, used, error`, `truncated`.
- `GoldenQuestion`: id, question, type (`factual | numeric | comparative | multi_hop`), relevance
  (`any | all`), spans of `(source pdf, page, verbatim quote)`.
- `SourceGuide`: `summary, fact_question, comparison_question, multi_hop_question,
  not_in_document_question`. LLM suggestions, **not** verified labels: never used for a metric.
- `PageContent`: `page_number, text, ocr, figure` (`figure`: a vision reading of a chart).
- `Figure` (`app/ingestion/figures.py`): `page_number, png, caption`.
- `FigureReading` (vision output, `app/generation/vision.py`): `kind (chart | diagram | table |
  photo | other), chart_type, title, x_axis, y_axis, series[{name, points[{label, value | None,
  approximate}]}], text, summary`. Photos and logos produce no passage.
- `QueryResponse` / `SourceOut` / `MetaResponse` (`api/schemas.py`): the JSON the frontend draws.

## External services and data

| Service | Used for | Cost |
|---|---|---|
| **Groq** (`openai/gpt-oss-120b`, reasoning effort low): default | per question: 1 small planning call + 1 answer call (+1 whole-document call on a miss); 1 guide call per upload | free tier: ~1,000 requests/day, **8,000 tokens/min and 200,000 tokens/day**. Planning ~1k tokens, a passages call ~3k, a second-pass call ~4k, so a question costs 4–8k tokens: roughly **25–40 questions a day**, and back-to-back questions often wait (shown, not counted). When the daily allowance runs out the reply says so and how long until it frees up |
| Google Gemini (`gemini-3.6-flash`): `LLM_PROVIDER=gemini` | same | free tier: **20 requests/day** |
| **Groq vision** (`qwen/qwen3.8-27b`, the only Groq model that takes images): uploads only | 1 call per figure, up to 15 per file; image sent as a base64 PNG (≤1280 px) | its own free-tier quota: **8,000 tokens/min, 1,000 requests/day** (daily token cap not checked). ~1.9k tokens per figure, so about 4 figures a minute; a 429 with a short `retry-after` is waited out. Chosen over Gemini after a side-by-side on 2026-11-29: Qwen read a two-series line chart exactly; Gemini returned 503 (busy) |
| Hugging Face Hub | one-time download of `BAAI/bge-small-en-v1.5` and `cross-encoder/ms-marco-MiniLM-L-6-v2` | free |
| arXiv | one-time download of the 18 benchmark PDFs (`make corpus`) | free |

No database. Everything runs in memory on a laptop. Uploaded sources and guides are gone when the
API restarts.

| Endpoint | Method | Purpose |
|---|---|---|
| `/api/health` | GET | liveness, source and chunk counts |
| `/api/meta` | GET | model name, strategies (`key, label, family, family_label, blurb`), default strategy, max upload size, fallback budget, benchmark rows (Recall@5, MRR@10 per strategy) |
| `/api/sources` | GET | sources in upload order with guide status, summary, case studies, `ocr_pages` and `figures` (charts read) |
| `/api/sources` | POST | multipart `file` (.pdf/.docx/.txt/.md/.png/.jpg/.jpeg, ≤20 MB), optional `?upload_id=` to track progress → `SourceOut` |
| `/api/uploads/{upload_id}` | GET | progress of an upload in flight: `{stage, done, total}`; 404 when unknown or finished |
| `/api/sources/{filename}` | DELETE | remove a source (204; 404 if unknown) |
| `/api/query` | POST | `{question, strategy="hybrid+rerank", generate=true, sources=[...], history=[{question, answer}]}` → `QueryResponse` (status, answered_from, claims[{kind, text, sources, chart_type}], sources, missing, standalone_question, search_queries, step timings incl. plan_seconds and strategy_seconds, fallback, passages, waited_seconds); 422 for an unknown strategy, no selected source, or more than 20 history turns |

**Known limitations:** the second pass is capped at ~8k characters to fit Groq's free tier, so on
a long booklet it reads the full pages around the best passages, not every page; a calculation that
needs values scattered over many pages can still miss some (raise `FALLBACK_MAX_CHARS` on a paid
tier or with Gemini). On a document of only 1–2 passages, BM25 scores every word at zero, so
keyword search returns nothing and the answer always comes from the whole-document read. Tables
without ruling lines are not detected as tables (their text is still read, cell by cell). Chart
reading is only as good as the vision model: values read off an axis are estimates (marked ≈), a
dense or blurry figure can be misread, and a file's figures beyond the 15th are not read. A figure
drawn as many separate small pieces may not be found as one chart.

## Design system

Chat-first and **soft-brutalist**, light mode: a light grey page with graph paper, white boxes with
2 px black borders and rounded corners, Space Grotesk headings in caps and JetBrains Mono labels. Hard
offset shadows only on the floating pieces (message box, settings menu, summary, citation bubble).
**At rest the page is black and white; colour appears only while the reader interacts** (hover, press,
focus, dragging a file, an answer being found, an open citation) from five `--pop-*` colours.
Two areas: the Sources column and the chat; settings open from a button inside the message box, and the
source summary floats in a box in the top-right corner. Replies are typed out client-side
(`web/src/lib/useTypewriter.ts`). Motion is GSAP (`web/src/lib/motion.ts`): every button lifts and fills
with its colour on hover and sinks when pressed (`usePress`), boxes land (`stamp`), the summary card
morphs between folded and open (Flip), icons draw themselves (DrawSVG), labels resolve out of block
characters (ScrambleText), plus a ticker, count-ups and speed bars; none with reduced motion. Colour tokens are CSS variables in `web/src/app/globals.css`
(`--bg`, `--card`, `--surface`, `--ink`, `--muted`, `--faint`, `--line`, `--accent`, `--accent-soft`,
`--good`, `--warn`, `--bad`) exposed to Tailwind as `bg-bg`, `text-muted`, etc. Details in
`web/README.md`.

## Dependencies

Runtime: `sentence-transformers` (brings `numpy`), `faiss-cpu`, `rank-bm25`, `pymupdf` (text and
table detection), `python-docx`, `opencv-python-headless` and `pytesseract` (OCR), `google-genai`,
`httpx` (Groq calls), `pydantic-settings`, `structlog`, `fastapi`, `uvicorn`, `python-multipart`.
Frontend (`web/package.json`): `next` 16, `react` 19, `tailwindcss` 4, `typescript`, `eslint`,
`lucide-react`, `gsap` and `@gsap/react` (animation). Dev: `pytest`, `pytest-asyncio`, `pytest-cov`, `ruff`, `mypy`. Managed with `uv`
(Python 3.11) and `npm` (Node 22+).

**System dependency: Tesseract**, only for scanned PDFs and photos (`brew install tesseract`).
Without it, text uploads work; OCR tests skip themselves.

## Configuration

Copy `.env.example` to `.env` and set `GROQ_API_KEY` (or `GROQ_KEY`). `LLM_PROVIDER` picks the
LLM (`groq`, the default, or `gemini`, which needs `GEMINI_API_KEY`). The API keys are the only
secrets; `.env` is gitignored. Other settings have defaults in `app/core/config.py` and can be
overridden by an environment variable of the same name in upper case, notably `TOP_K` (5 per
search), `MAX_PASSAGES` (8), `QUERY_PLANNING` (true), `HISTORY_TURNS` (3),
`FALLBACK_MAX_CHARS` (8,000), `RATE_LIMIT_MAX_WAIT_SECONDS` (90), chunk size/overlap and model
names. Figures: `FIGURE_READING` (true; false leaves charts to OCR), `VISION_MODEL`
(`qwen/qwen3.8-27b`), `MAX_FIGURES_PER_FILE` (15), `VISION_MAX_TOKENS`, `VISION_TIMEOUT_SECONDS`.
The vision model uses the same `GROQ_API_KEY`; with `LLM_PROVIDER=gemini` figures are not read.

Frontend: `NEXT_PUBLIC_API_URL` (default `http://localhost:8000`). Public by design; never a secret.

## Running it

```bash
uv sync                 # install Python deps
make api                # notebook API at http://localhost:8000 (docs at /docs)
make web                # notebook UI at http://localhost:3000 (second terminal)

make corpus             # download the 18 benchmark PDFs (once; needed for the evals)
make test               # unit + integration tests, 70% coverage gate
make eval               # headline Recall@k for hybrid+rerank
make eval-ablation      # all six retrievers
make eval-sweep         # chunk size / overlap sweep (slow)
make eval-calibrate     # abstention threshold sweep (eval only)
make eval-ocr           # OCR clean-up ablation (needs Tesseract + photos)
```

**Demo tip:** Groq's free tier allows ~8,000 tokens a minute and 200,000 a day, so **don't test
heavily on demo day**: a full rehearsal can use up the daily allowance. Upload files a minute before
presenting (the guide call is large), then ask at a talking pace. Compare mode makes 3–6 LLM calls,
so it may pause for the rate limit; the pause is shown and not counted in the timings.
