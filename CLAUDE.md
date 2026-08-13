# Hybrid Search Engine — Claude Code Context

A search API combining Pinecone (vector search) with an in-memory BM25
index (keyword search), fused via weighted scoring or Reciprocal Rank
Fusion, with optional Gemini-based contextual chunk enrichment.

Standalone service, not an MCP server — same as the research-agent and
memory-agent projects.

## Project layout

```
src/
  types.ts       Shared types
  util.ts        chunkArray, mapWithConcurrency
  chunker.ts     chunk_document — sentence-boundary-aware overlapping chunks
  bm25.ts        BM25Index class — inverted-index keyword search
  bm25-store.ts  Shared BM25Index singleton
  scoring.ts     minMaxNormalize, combineWeighted (hybrid_search's fusion),
                 combineRRF (rrf_search's fusion) — all pure functions
  embeddings.ts  get_embedding / get_embeddings_batch — Ollama or Gemini
  pinecone.ts    setupPineconeIndex, getIndex
  indexing.ts    index_document — chunk → embed → upsert → BM25
  contextual.ts  enrich_chunk_with_context, index_with_contextual_retrieval
  search.ts      embed_query, vector_search, keyword_search, hybrid_search, rrf_search
  server.ts      Hono API: POST /index, POST /search, GET /health
  index.ts       Entry point (sets up Pinecone, starts the server)
scripts/
  test-offline.ts    Chunker/BM25/fusion checks, no network required
  compare-search.ts  Deliverable #5: vector-only vs BM25-only vs hybrid vs RRF
```

## How the pieces relate

- `scoring.ts` is deliberately decoupled from Pinecone and BM25 — it
  operates on plain `RankedCandidate[]` arrays (`{id, text, metadata,
  score}`). That's what makes `combineWeighted`/`combineRRF` testable with
  synthetic data in `test-offline.ts` without touching either search
  backend.
- `search.ts`'s `hybridSearch`/`rrfSearch` are thin: they call
  `embedQuery`, run `vectorSearch` and `keywordSearch` in parallel, map
  each result list into `RankedCandidate[]`, and hand off to `scoring.ts`.
- `indexing.ts` and `contextual.ts` are near-duplicates by design (per the
  lab's own framing of `index_with_contextual_retrieval` as "same as
  index_document() but..."), not refactored into one shared function, so
  each stays easy to read as a standalone pipeline.
- `bm25-store.ts` exists because `bm25Index` needs to be reachable from
  `indexing.ts`, `contextual.ts`, `search.ts`, and `server.ts` (for
  `/health`'s `bm25_docs` count) — a single module-level singleton avoids
  passing it through every function signature.

## Two real SDK/spec gaps worth knowing about

1. **Pinecone's v8 SDK requires `format: "enum"`-style constraints don't
   apply here, but its metadata type does**: `ChunkMetadata` needed an
   explicit index signature (`[key: string]: string | number | boolean`)
   to satisfy Pinecone's `RecordMetadata` constraint — a plain interface
   without one fails to type-check against `index.upsert()`.
2. **Ollama vs. deployment**: same tension as the memory-agent lab. This
   project defaults local dev to Ollama (384-dim, matches the lab's
   Pinecone index spec exactly) and deployment to Gemini's
   `text-embedding-004` (768-dim) via `EMBEDDING_PROVIDER`. The dimension
   mismatch is real and matters — see README's "A note on Ollama and
   deployment."

## Useful things to ask Claude Code to do here

- "Walk through what happens if `hybrid_search` and `rrf_search` are
  called on a query with zero BM25 matches" — a good way to verify
  `combineWeighted`/`combineRRF` degrade to pure vector ranking rather
  than erroring, since `bm25Results` would just be an empty array.
- "Trace how `EMBEDDING_PROVIDER=gemini` interacts with the Pinecone index
  dimension" — useful for catching the 384-vs-768 mismatch before it
  causes a runtime upsert failure instead of a clear error.
- "Review whether BM25's postings-based implementation in `bm25.ts`
  actually avoids the O(docs) scan the lab's naive description implies" —
  it does (search cost scales with term postings list size, not corpus
  size), worth understanding why.

## Dev commands

- `npm install`
- `npm run test:offline` — 26 checks, no Pinecone/Ollama/Gemini required
- `npm run dev` — start the API locally with `tsx`
- `npm run compare` — deliverable #5: indexes a small mixed corpus, runs
  vector-only, BM25-only, hybrid, and RRF on the same queries, prints all
  four side by side (needs `PINECONE_API_KEY` + embeddings configured)
- `npm run build && npm start` — compiled version
