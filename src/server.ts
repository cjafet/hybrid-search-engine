import { Hono } from "hono";
import { indexDocument } from "./indexing.js";
import { indexWithContextualRetrieval } from "./contextual.js";
import { hybridSearch, rrfSearch } from "./search.js";
import { bm25Index } from "./bm25-store.js";

interface IndexRequestBody {
  doc_id?: unknown;
  title?: unknown;
  text?: unknown;
  // Not in the lab's own endpoint spec, but Step 5 (contextual retrieval)
  // has no other way to be triggered via the API without this — added as
  // an explicit, documented opt-in rather than silently deviating. See
  // README.
  contextual?: unknown;
}

interface SearchRequestBody {
  query?: unknown;
  limit?: unknown;
  vector_weight?: unknown;
  bm25_weight?: unknown;
  method?: unknown;
}

export const app = new Hono();

app.get("/health", (c) => c.json({ status: "ok", bm25_docs: bm25Index.size }));

app.post("/index", async (c) => {
  let body: IndexRequestBody;
  try {
    body = await c.req.json();
  } catch {
    return c.json({ error: "Request body must be valid JSON" }, 400);
  }

  const { doc_id, title, text } = body;
  if (typeof doc_id !== "string" || doc_id.trim().length === 0) {
    return c.json({ error: "'doc_id' is required and must be a non-empty string" }, 400);
  }
  if (typeof title !== "string" || title.trim().length === 0) {
    return c.json({ error: "'title' is required and must be a non-empty string" }, 400);
  }
  if (typeof text !== "string" || text.trim().length === 0) {
    return c.json({ error: "'text' is required and must be a non-empty string" }, 400);
  }

  try {
    const stats =
      body.contextual === true
        ? await indexWithContextualRetrieval(doc_id, title, text)
        : await indexDocument(doc_id, title, text);
    return c.json(stats);
  } catch (err) {
    return c.json({ error: err instanceof Error ? err.message : String(err) }, 500);
  }
});

app.post("/search", async (c) => {
  let body: SearchRequestBody;
  try {
    body = await c.req.json();
  } catch {
    return c.json({ error: "Request body must be valid JSON" }, 400);
  }

  const { query } = body;
  if (typeof query !== "string" || query.trim().length === 0) {
    return c.json({ error: "'query' is required and must be a non-empty string" }, 400);
  }

  const limit = typeof body.limit === "number" && body.limit > 0 ? Math.floor(body.limit) : 10;
  const vectorWeight = typeof body.vector_weight === "number" ? body.vector_weight : 0.7;
  const bm25Weight = typeof body.bm25_weight === "number" ? body.bm25_weight : 0.3;
  const method = body.method === "rrf" ? "rrf" : "weighted";

  try {
    const results =
      method === "rrf"
        ? await rrfSearch(query.trim(), limit)
        : await hybridSearch(query.trim(), limit, vectorWeight, bm25Weight);
    return c.json({ results, count: results.length });
  } catch (err) {
    return c.json({ error: err instanceof Error ? err.message : String(err) }, 500);
  }
});
