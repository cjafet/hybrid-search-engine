import { chunkDocument } from "./chunker.js";
import { getEmbeddingsBatch } from "./embeddings.js";
import { getIndex } from "./pinecone.js";
import { bm25Index } from "./bm25-store.js";
import { chunkArray } from "./util.js";
import type { IndexStats, ChunkMetadata } from "./types.js";

const EMBED_BATCH_SIZE = 64;
const UPSERT_BATCH_SIZE = 100;

/**
 * index_document — the full non-contextual pipeline: chunk the document,
 * batch-embed chunks (batches of ~64), upsert to Pinecone (batches of
 * 100, id format `{doc_id}_{chunk_id}`), and add every chunk to the BM25
 * index under the same id so both search paths can find it.
 */
export async function indexDocument(docId: string, title: string, text: string): Promise<IndexStats> {
  const chunks = chunkDocument(text);
  const index = getIndex();

  for (const batch of chunkArray(chunks, EMBED_BATCH_SIZE)) {
    const embeddings = await getEmbeddingsBatch(batch.map((c) => c.text));

    const records = batch.map((chunk, i) => ({
      id: `${docId}_${chunk.id}`,
      values: embeddings[i],
      metadata: {
        doc_id: docId,
        title,
        text: chunk.text,
        chunk_index: chunk.chunk_index,
        contextual: false,
      } satisfies ChunkMetadata,
    }));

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
