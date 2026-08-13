// Checks everything in this project that doesn't require Pinecone, Ollama,
// or Gemini: the chunker's sentence-boundary logic and overlap guarantees,
// BM25's tokenization/scoring/keyword-isolation behavior (the spec's own
// verification steps for Step 3), and the weighted/RRF fusion math in
// isolation, using synthetic candidate lists instead of real search
// results. Also checks the API's request validation. Run with
// `npm run test:offline`.

import { chunkDocument } from "../src/chunker.js";
import { BM25Index } from "../src/bm25.js";
import { minMaxNormalize, combineWeighted, combineRRF, type RankedCandidate } from "../src/scoring.js";
import { app } from "../src/server.js";

let failures = 0;

function assert(condition: boolean, message: string) {
  if (condition) {
    console.log(`  ok  - ${message}`);
  } else {
    console.error(`  FAIL - ${message}`);
    failures++;
  }
}

function main() {
  console.log("chunk_document");
  {
    const sentences = Array.from(
      { length: 40 },
      (_, i) => `Sentence number ${i}: the quick brown fox jumps over the lazy dog near the riverbank. `
    );
    const longText = sentences.join("");
    const chunks = chunkDocument(longText, 500, 100);

    assert(chunks.length > 1, "a long text produces multiple chunks");
    assert(
      chunks.every((c) => c.text.length <= 500),
      "no chunk exceeds chunk_size (sentence-boundary breaking only shortens, never lengthens)"
    );
    assert(
      chunks.slice(0, -1).every((c) => c.text.length > 250),
      "non-final chunks are not implausibly short (sentence break only applies past 50% of chunk_size)"
    );

    let overlapsExist = true;
    for (let i = 0; i < chunks.length - 1; i++) {
      if (chunks[i + 1].start >= chunks[i].end) overlapsExist = false;
    }
    assert(overlapsExist, "consecutive chunks actually overlap in character position");

    const ids = new Set(chunks.map((c) => c.id));
    assert(ids.size === chunks.length, "chunk ids (MD5 hashes) are unique across the document");

    assert(
      chunks.every((c, i) => c.chunk_index === i),
      "chunk_index is sequential starting from 0"
    );
  }
  {
    // Progress guarantee: pathological overlap shouldn't infinite-loop.
    const text = "a".repeat(1000);
    const chunks = chunkDocument(text, 100, 99);
    assert(chunks.length > 0 && chunks.length < 1000, "near-maximal overlap still terminates and makes progress");
  }
  {
    const empty = chunkDocument("", 500, 100);
    assert(empty.length === 0, "empty text produces zero chunks");
  }

  console.log("BM25Index.tokenize");
  {
    const tokens = BM25Index.tokenize("The Quick-Brown Fox, and the Lazy Dog!");
    assert(!tokens.includes("the"), "stop word 'the' is removed");
    assert(!tokens.includes("and"), "stop word 'and' is removed");
    assert(tokens.includes("quick"), "lowercases and extracts real tokens");
    assert(tokens.includes("brown"), "splits on punctuation correctly");
  }

  console.log("BM25Index keyword isolation (spec's own verification step)");
  {
    const bm25 = new BM25Index();
    bm25.addDocument("d1", "Hybrid search combines vector similarity with keyword matching.", {});
    bm25.addDocument("d2", "The weather today is sunny with a light breeze.", {});
    bm25.addDocument("d3", "Our roadmap includes a new dashboard for Q3.", {});

    const results = bm25.search("hybrid vector keyword", 10);
    assert(results.length === 1, "a query matching only one document returns exactly that one");
    assert(results.length > 0 && results[0].id === "d1", "the correct document is returned");

    const noMatch = bm25.search("nonexistent zzqqxx term", 10);
    assert(noMatch.length === 0, "a query with no matching terms returns an empty result set");

    assert(
      results.every((r) => r.score > 0),
      "returned scores are positive"
    );
    assert(bm25.size === 3, "size reflects the number of indexed documents");
  }
  {
    // More relevant doc (term appears more, in a shorter doc) should outscore a longer, less relevant one.
    const bm25 = new BM25Index();
    bm25.addDocument("short", "database database database indexing.", {});
    bm25.addDocument("long", "database systems are widely used. " + "padding text here. ".repeat(20), {});
    const results = bm25.search("database", 10);
    assert(
      results.length === 2 && results[0].id === "short",
      "a document with higher term density ranks above a longer, sparser one"
    );
  }
  {
    // Re-adding a doc_id should not corrupt document frequency counts.
    const bm25 = new BM25Index();
    bm25.addDocument("d1", "apple banana", {});
    bm25.addDocument("d1", "apple banana", {}); // re-index same id
    assert(bm25.size === 1, "re-adding the same doc_id does not double-count it");
  }

  console.log("min_max_normalize edge case");
  {
    const uniform = new Map([["a", 3], ["b", 3], ["c", 3]]);
    const norm = minMaxNormalize(uniform);
    assert(
      [...norm.values()].every((v) => v === 0),
      "when max === min, range is treated as 1.0 so all scores normalize to 0"
    );
    const spread = new Map([["a", 0], ["b", 10]]);
    const normSpread = minMaxNormalize(spread);
    assert(normSpread.get("a") === 0 && normSpread.get("b") === 1, "min maps to 0, max maps to 1");
  }

  console.log("combineWeighted (synthetic candidates, no network)");
  {
    const vectorResults: RankedCandidate[] = [
      { id: "a", text: "a", metadata: {}, score: 0.9 },
      { id: "b", text: "b", metadata: {}, score: 0.5 },
    ];
    const bm25Results: RankedCandidate[] = [
      { id: "b", text: "b", metadata: {}, score: 8 },
      { id: "c", text: "c", metadata: {}, score: 2 },
    ];
    const results = combineWeighted(vectorResults, bm25Results, 0.7, 0.3, 10);

    assert(results.length === 3, "merges candidates from both lists, deduplicated by id");
    assert(
      results.every((r) => "hybrid_score" in r && "vector_score" in r && "bm25_score" in r),
      "every result carries hybrid_score, vector_score, and bm25_score"
    );
    const a = results.find((r) => r.id === "a")!;
    assert(a.bm25_score === 0, "a candidate missing from one side gets 0 for that side, not excluded");
    const sorted = [...results].sort((x, y) => y.hybrid_score - x.hybrid_score);
    assert(JSON.stringify(results) === JSON.stringify(sorted), "results are sorted by hybrid_score descending");
  }

  console.log("combineRRF (synthetic candidates, no network)");
  {
    const vectorResults: RankedCandidate[] = [
      { id: "a", text: "a", metadata: {}, score: 0.9 },
      { id: "b", text: "b", metadata: {}, score: 0.5 },
    ];
    const bm25Results: RankedCandidate[] = [
      { id: "b", text: "b", metadata: {}, score: 8 },
      { id: "c", text: "c", metadata: {}, score: 2 },
    ];
    const k = 60;
    const results = combineRRF(vectorResults, bm25Results, k, 10);

    const bResult = results.find((r) => r.id === "b")!;
    const expectedB = 1 / (k + 1 + 1) + 1 / (k + 0 + 1); // rank 1 in vector list, rank 0 in bm25 list
    assert(
      Math.abs(bResult.rrf_score - expectedB) < 1e-9,
      "an item appearing in both lists sums both rank-based contributions correctly"
    );

    const aResult = results.find((r) => r.id === "a")!;
    const expectedA = 1 / (k + 0 + 1); // rank 0 in vector list only
    assert(Math.abs(aResult.rrf_score - expectedA) < 1e-9, "an item in only one list gets only that contribution");

    assert(results[0].id === "b", "the item favored by both lists ranks first");
  }

  console.log("POST /index validation");
  {
    // No await needed for validation-only paths, but app.request returns a Promise either way.
  }
}

async function testApiValidation() {
  console.log("POST /index and /search validation (no Pinecone/embeddings needed for these paths)");
  {
    const res = await app.request("/index", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({}),
    });
    assert(res.status === 400, "rejects /index with no doc_id, title, or text");
  }
  {
    const res = await app.request("/search", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({}),
    });
    assert(res.status === 400, "rejects /search with no query");
  }
  {
    const res = await app.request("/health");
    const body = await res.json();
    assert(res.status === 200 && body.status === "ok" && typeof body.bm25_docs === "number", "GET /health returns status and bm25_docs");
  }
}

main();
await testApiValidation();

console.log();
if (failures > 0) {
  console.error(`${failures} check(s) failed.`);
  process.exitCode = 1;
} else {
  console.log("All offline checks passed.");
}
