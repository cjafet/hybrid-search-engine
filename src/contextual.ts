import { GoogleGenerativeAI } from "@google/generative-ai";
import { chunkDocument } from "./chunker.js";
import { getEmbeddingsBatch } from "./embeddings.js";
import { getIndex } from "./pinecone.js";
import { bm25Index } from "./bm25-store.js";
import { chunkArray, mapWithConcurrency } from "./util.js";
import type { IndexStats, ChunkMetadata } from "./types.js";

const MODEL_NAME = "gemini-2.0-flash";
const MAX_DOC_EXCERPT_CHARS = 3000;
const ENRICH_CONCURRENCY = 4; // keep this modest — it's one Gemini call per chunk
const EMBED_BATCH_SIZE = 64;
const UPSERT_BATCH_SIZE = 100;

/**
 * enrich_chunk_with_context — asks Gemini for a 1-2 sentence prefix that
 * situates this chunk within the document, then returns
 * "{prefix}\n\n{chunk}". This is what "contextual retrieval" means here:
 * the chunk that actually gets embedded/indexed carries a bit of
 * document-level context it wouldn't otherwise have in isolation.
 */
export async function enrichChunkWithContext(
  documentTitle: string,
  fullDocument: string,
  chunk: string
): Promise<string> {
  const apiKey = process.env.GOOGLE_API_KEY;
  if (!apiKey) {
    throw new Error("GOOGLE_API_KEY is required for contextual retrieval");
  }

  const genAI = new GoogleGenerativeAI(apiKey);
  const model = genAI.getGenerativeModel({ model: MODEL_NAME });
  const docExcerpt = fullDocument.slice(0, MAX_DOC_EXCERPT_CHARS);

  const prompt = `You are preparing a chunk of a document for a search index.

Document title: ${documentTitle}

Document excerpt (may be truncated):
"""
${docExcerpt}
"""

Chunk to contextualize:
"""
${chunk}
"""

Write a 1-2 sentence prefix that situates this chunk within the document — what it's about and how it relates to the rest. Do not repeat the chunk's text verbatim. Respond with ONLY the prefix, no preamble, no quotes, no markdown.`;

  const result = await model.generateContent(prompt);
  const prefix = result.response.text().trim();
  return `${prefix}\n\n${chunk}`;
}

/**
 * index_with_contextual_retrieval — same pipeline as index_document, but
 * every chunk is enriched (concurrency-limited, since it's one Gemini
 * call per chunk) before embedding. The enriched text — not the original
 * chunk — is what gets stored in Pinecone metadata and indexed in BM25,
 * per the spec.
 */
export async function indexWithContextualRetrieval(
  docId: string,
  title: string,
  text: string
): Promise<IndexStats> {
  const chunks = chunkDocument(text);
  const index = getIndex();

  const enrichedTexts = await mapWithConcurrency(chunks, ENRICH_CONCURRENCY, (chunk) =>
    enrichChunkWithContext(title, text, chunk.text)
  );

  const indices = chunks.map((_, i) => i);
  for (const batchIndices of chunkArray(indices, EMBED_BATCH_SIZE)) {
    const batchTexts = batchIndices.map((i) => enrichedTexts[i]);
    const embeddings = await getEmbeddingsBatch(batchTexts);

    const records = batchIndices.map((chunkIdx, i) => {
      const chunk = chunks[chunkIdx];
      const enriched = enrichedTexts[chunkIdx];
      return {
        id: `${docId}_${chunk.id}`,
        values: embeddings[i],
        metadata: {
          doc_id: docId,
          title,
          text: enriched,
          chunk_index: chunk.chunk_index,
          contextual: true,
        } satisfies ChunkMetadata,
      };
    });

    for (const upsertBatch of chunkArray(records, UPSERT_BATCH_SIZE)) {
      await index.upsert({ records: upsertBatch });
    }

    records.forEach((r) => {
      bm25Index.addDocument(r.id, r.metadata.text, {
        doc_id: r.metadata.doc_id,
        title: r.metadata.title,
        chunk_index: r.metadata.chunk_index,
      });
    });
  }

  return { doc_id: docId, chunks_indexed: chunks.length, total_chars: text.length };
}
