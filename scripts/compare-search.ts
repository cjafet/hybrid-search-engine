import "dotenv/config";
import { setupPineconeIndex } from "../src/pinecone.js";
import { indexDocument } from "../src/indexing.js";
import { vectorSearch, keywordSearch, hybridSearch, rrfSearch, embedQuery } from "../src/search.js";

// A small corpus deliberately mixing exact-term-heavy and paraphrase-heavy
// content, so the vector-only and BM25-only paths diverge visibly.
const DOCS = [
  {
    doc_id: "doc-hybrid",
    title: "Introduction to Hybrid Search",
    text: "Hybrid search combines the strengths of vector-based semantic search with traditional keyword-based search. Vector search excels at understanding meaning and context, while keyword search is better at exact term matching and handling rare terms. By combining both approaches with weighted scoring, hybrid search achieves better recall and precision than either method alone.",
  },
  {
    doc_id: "doc-bm25",
    title: "BM25 Explained",
    text: "BM25 is a ranking function used by search engines to estimate the relevance of documents to a given search query. It is based on the probabilistic retrieval framework and improves on simpler term-frequency approaches by accounting for document length and term saturation.",
  },
  {
    doc_id: "doc-embeddings",
    title: "Understanding Text Embeddings",
    text: "A text embedding is a numerical vector representation of a piece of text, positioned in a high-dimensional space such that semantically similar pieces of text end up close together. Embeddings power semantic search, recommendation systems, and clustering.",
  },
  {
    doc_id: "doc-unrelated",
    title: "A Guide to Sourdough Bread",
    text: "Sourdough bread relies on a fermented starter culture of wild yeast and lactic acid bacteria. The long fermentation time develops flavor and makes the bread easier to digest for some people compared to commercially yeasted bread.",
  },
];

const QUERIES = [
  "how does semantic search work with keywords", // paraphrased/conceptual — should favor vector
  "BM25 ranking function", // exact technical term — should favor keyword
];

function printResults(label: string, results: Array<{ id: string; text: string } & Record<string, unknown>>) {
  console.log(`\n  ${label}`);
  if (results.length === 0) {
    console.log("    (no results)");
    return;
  }
  results.forEach((r, i) => {
    const scoreFields = Object.entries(r)
      .filter(([k]) => k.endsWith("_score"))
      .map(([k, v]) => `${k}=${typeof v === "number" ? v.toFixed(3) : v}`)
      .join(" ");
    console.log(`    ${i + 1}. [${r.id}] ${scoreFields}`);
    console.log(`       "${r.text.slice(0, 90).replace(/\s+/g, " ")}${r.text.length > 90 ? "..." : ""}"`);
  });
}

async function main() {
  console.log("Setting up Pinecone index...");
  await setupPineconeIndex();

  console.log("Indexing sample corpus...");
  for (const doc of DOCS) {
    const stats = await indexDocument(doc.doc_id, doc.title, doc.text);
    console.log(`  ${doc.doc_id}: ${stats.chunks_indexed} chunk(s)`);
  }

  for (const query of QUERIES) {
    console.log("\n" + "=".repeat(70));
    console.log(`Query: "${query}"`);
    console.log("=".repeat(70));

    const queryEmbedding = await embedQuery(query);
    const vectorOnly = await vectorSearch(queryEmbedding, 5);
    const bm25Only = keywordSearch(query, 5);
    const hybrid = await hybridSearch(query, 5);
    const rrf = await rrfSearch(query, 5);

    printResults("VECTOR-ONLY", vectorOnly);
    printResults("BM25-ONLY", bm25Only);
    printResults("HYBRID (weighted 0.7/0.3)", hybrid);
    printResults("RRF (k=60)", rrf);
  }

  console.log(
    "\nCompare which documents surface in vector-only vs. BM25-only for each query above — " +
      "that's the concrete difference deliverable #5 asks for."
  );
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
