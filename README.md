# Hybrid Search Engine

A search API combining Pinecone vector search with an in-memory BM25
keyword index, fused via weighted scoring or Reciprocal Rank Fusion (RRF),
with optional Gemini-based contextual chunk enrichment.

## How this maps to the lab

| Lab step | Where |
|---|---|
| Step 1: Pinecone setup | `src/pinecone.ts` — `setupPineconeIndex()` |
| Step 2: Document indexing | `src/chunker.ts`, `src/embeddings.ts`, `src/indexing.ts` |
| Step 3: BM25 | `src/bm25.ts` — `BM25Index` class |
| Step 4: Hybrid search | `src/scoring.ts`, `src/search.ts` — `hybridSearch`, `rrfSearch` |
| Step 5: Contextual retrieval (optional) | `src/contextual.ts` |
| Step 6: API + deploy | `src/server.ts`, `src/index.ts`, `Dockerfile`, `railway.json` / `render.yaml` |

**Deliverable #5** ("comparison showing hybrid vs. vector-only vs.
BM25-only") is `scripts/compare-search.ts` — see `WALKTHROUGH.md`.

## Project layout

```
src/
  types.ts       Shared types
  util.ts        chunkArray, mapWithConcurrency
  chunker.ts     chunk_document
  bm25.ts        BM25Index (inverted-index keyword search)
  bm25-store.ts  Shared BM25Index singleton
  scoring.ts     minMaxNormalize, combineWeighted, combineRRF
  embeddings.ts  get_embedding / get_embeddings_batch
  pinecone.ts    setupPineconeIndex, getIndex
  indexing.ts    index_document
  contextual.ts  enrich_chunk_with_context, index_with_contextual_retrieval
  search.ts      embed_query, vector_search, keyword_search, hybrid_search, rrf_search
  server.ts      Hono REST API
  index.ts       Entry point
scripts/
  test-offline.ts    Pure-logic checks — chunker, BM25, fusion math
  compare-search.ts  Live comparison (deliverable #5)
CLAUDE.md          Context for using Claude Code on this project
WALKTHROUGH.md      Full step-by-step demo script
Dockerfile          Deployment build
railway.json / render.yaml
```

## Prerequisites

- Node.js 20+
- A Pinecone account and API key — free tier at [app.pinecone.io](https://app.pinecone.io)
- A Google AI (Gemini) API key — free tier at [aistudio.google.com](https://aistudio.google.com) (required for contextual retrieval; optional otherwise unless using it for embeddings)
- **For embeddings, one of:**
  - [Ollama](https://ollama.com) locally, with `ollama pull all-minilm` — matches the lab spec exactly, 384 dims.
  - `EMBEDDING_PROVIDER=gemini` — Gemini's hosted `text-embedding-004`, 768 dims, no local process (see the dimension note below).

## Setup

```bash
npm install
cp .env.example .env
# edit .env: set PINECONE_API_KEY (and GOOGLE_API_KEY if using contextual retrieval or the gemini embedding provider)
```

## Run it

**Offline checks first** (no keys or network needed):
```bash
npm run test:offline
```

**Live comparison** (deliverable #5, needs Pinecone + embeddings configured):
```bash
npm run compare
```

**As a REST API:**
```bash
npm run build && npm start
# or: npm run dev
```

Full curl examples for `/index` and `/search` (both `weighted` and `rrf`
methods) are in `WALKTHROUGH.md`.

## API

| Method | Path | Body | Returns |
|---|---|---|---|
| `POST` | `/index` | `{ doc_id, title, text, contextual?: boolean }` | `{ doc_id, chunks_indexed, total_chars }` |
| `POST` | `/search` | `{ query, limit?, vector_weight?, bm25_weight?, method?: "weighted" \| "rrf" }` | `{ results: [...], count }` |
| `GET` | `/health` | — | `{ status: "ok", bm25_docs: number }` |

**A note on `contextual`**: the lab's own endpoint spec for `/index` only
lists `doc_id`/`title`/`text`, but Step 5's `index_with_contextual_retrieval`
has no way to be invoked through the API without some kind of flag — I
added `contextual: true` as an explicit, backward-compatible opt-in rather
than silently picking one behavior. Omit it (or set it `false`) and
`/index` behaves exactly as the spec describes.

## Design notes

- **`scoring.ts` is intentionally decoupled from both search backends** —
  `combineWeighted`/`combineRRF` take plain `RankedCandidate[]` arrays, not
  Pinecone or BM25 result types. That's what makes them testable with
  synthetic data in `test-offline.ts` without touching Pinecone, Ollama,
  or Gemini at all.
- **BM25 is a real inverted index, not a linear scan.** The lab describes
  `df`/`documents` as flat maps you'd scan per query term; this
  implementation maintains `postings: Map<term, Map<docId, tf>>`, so a
  search only touches documents that actually contain each query term,
  not the whole corpus. Same scoring formula, better big-O.
- **Why `hybrid_search`/`rrf_search` over-fetch (`limit * 3`) before
  fusing**: pulling only `limit` results from each side, then merging,
  biases the final ranking toward whichever side happened to fill its
  quota first. A larger shared candidate pool gives the fusion something
  real to rank over.

## A note on Ollama and deployment

Same tension as the memory-agent lab: the spec's TypeScript hint says use
Ollama locally, and separately asks for deployment to Railway/Render,
where Ollama has nowhere to run. This project resolves it with
`EMBEDDING_PROVIDER` (`ollama` for local dev, `gemini` for deployment) —
but here it matters more, because the two providers produce **different
vector dimensions** (384 vs. 768), and Pinecone indexes have a fixed
dimension set at creation time.

Practically:
- Pick one provider **before** you create your Pinecone index, and set
  `PINECONE_DIMENSION` to match (384 for Ollama, 768 for Gemini).
- Don't switch providers on data already indexed under the other
  dimension — Pinecone will reject upserts with mismatched vector length
  outright (a hard error, not silent corruption, which is the safer
  failure mode here compared to the memory-agent lab's SQLite version).
- The `Dockerfile` and `render.yaml` default the deployed environment to
  `gemini` / 768 dims for this reason — if you want the deployed instance
  to match a 384-dim index you built locally with Ollama, you'd need to
  run Ollama as a separate reachable service instead (out of scope here,
  but worth knowing it's the "do it properly" alternative).

## A note on BM25 persistence

Unlike Pinecone's vectors, the BM25 index is **in-memory only** — it does
not survive a process restart or redeploy. This matches the lab's own
"in-memory BM25 index" framing exactly, but it's worth being explicit
about the consequence: after any restart, `/search` will still return
vector results from Pinecone but zero BM25 results until you re-run
`/index` for your documents. A production version of this would persist
the BM25 corpus (e.g. to the same Postgres/SQLite store discussed in the
memory-agent lab's scaling notes) — intentionally out of scope for this
lab, but the gap is real and worth knowing about before relying on this
in anything long-running.

## Deploy

```bash
railway login && railway init && railway up
```
Then in the dashboard: set `PINECONE_API_KEY`, `GOOGLE_API_KEY`, confirm
`EMBEDDING_PROVIDER=gemini` and `PINECONE_DIMENSION=768`. Or use
`render.yaml` via Render's Blueprint flow with the same env vars.
