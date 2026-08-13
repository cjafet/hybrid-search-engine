# End-to-End Walkthrough

## 1. Install and configure

```bash
npm install
cp .env.example .env
# edit .env: set PINECONE_API_KEY
```

**Embeddings — pick one:**

- **Ollama (matches the lab spec exactly, local only, 384 dims):**
  ```bash
  ollama pull all-minilm
  ollama serve
  ```
  Leave `EMBEDDING_PROVIDER=ollama` (the default) and
  `PINECONE_DIMENSION=384` in `.env`.

- **Gemini-hosted (no local process, 768 dims):**
  ```
  EMBEDDING_PROVIDER=gemini
  PINECONE_DIMENSION=768
  ```
  Only needs `GOOGLE_API_KEY`. Only use this for a *fresh* Pinecone index —
  see README's dimension-mismatch note.

**Contextual retrieval (Step 5, optional):** just needs `GOOGLE_API_KEY`
set — no separate flag beyond what `/index`'s `contextual: true` field or
`indexWithContextualRetrieval()` uses directly.

## 2. Offline checks first

```bash
npm run test:offline
```
26 checks, no network needed: chunking (overlap, sentence-boundary
breaks, id uniqueness, termination guarantees), BM25 (the spec's own
"keyword matching only one doc" verification step, term-density ranking,
re-index safety), score fusion (min-max normalization's edge case,
weighted combination, RRF's rank-based math), and API request validation.

## 3. Run the comparison script (deliverable #5)

```bash
npm run compare
```
Indexes 4 small documents (mixing exact-terminology and paraphrase-style
content on purpose) and runs 2 queries through all four search modes —
vector-only, BM25-only, weighted hybrid, and RRF — printing them side by
side. Expected pattern: the query `"BM25 ranking function"` should
noticeably favor `doc-bm25` under BM25-only and hybrid/RRF, while a more
conceptual query should show vector-only surfacing semantically related
docs that share no exact vocabulary.

## 4. Run it as an API

```bash
npm run build && npm start
```

```bash
curl http://localhost:8000/health

curl -X POST http://localhost:8000/index \
  -H "Content-Type: application/json" \
  -d '{
    "doc_id": "doc1",
    "title": "Introduction to Hybrid Search",
    "text": "Hybrid search combines the strengths of vector-based semantic search with traditional keyword-based search. Vector search excels at understanding meaning and context, while keyword search is better at exact term matching and handling rare terms. By combining both approaches with weighted scoring, hybrid search achieves better recall and precision than either method alone."
  }'

curl -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  -d '{"query": "how does semantic search work with keywords", "limit": 5}'

curl -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  -d '{"query": "vector and keyword combination", "limit": 5, "method": "rrf"}'
```

To index with contextual retrieval enabled, add `"contextual": true` to
the `/index` request body (this flag isn't in the lab's own endpoint spec
— see README for why it's here).

## 5. Deploy

```bash
railway login && railway init && railway up
```

Then in the dashboard:
1. Set `PINECONE_API_KEY` and `GOOGLE_API_KEY`.
2. Confirm `EMBEDDING_PROVIDER=gemini` and `PINECONE_DIMENSION=768` are
   set (the `Dockerfile` defaults the provider, but the Pinecone
   dimension has to match — see README).
3. **Know the BM25 limitation going in**: it's in-memory and rebuilds
   empty on every redeploy or restart, unlike Pinecone's vectors which
   persist. You'll need to re-run `/index` for your documents after any
   deploy. See README for what a production fix looks like.

Verify: `curl https://<your-app>.up.railway.app/health`.

---

## Recording your own demo

1. Start screen recording.
2. `npm run test:offline` — show all 26 checks passing.
3. `npm run compare` — narrate as results print: point out where
   vector-only and BM25-only diverge for the two different query styles,
   and how hybrid/RRF pull from both.
4. Index a document and run both search methods (`weighted` and `rrf`)
   through the HTTP API with `curl`, showing the same behavior over the
   network.
5. If demoing contextual retrieval: index the same document twice — once
   plain, once with `"contextual": true` — and compare the `text` field
   in each result's metadata to show the enrichment prefix.
6. Stop recording.
