import { getIndex } from "./pinecone.js";
import { bm25Index } from "./bm25-store.js";
import { getEmbedding } from "./embeddings.js";
import { combineWeighted, combineRRF, type RankedCandidate, type WeightedResult, type RrfResult } from "./scoring.js";
import type { SearchResult } from "./types.js";

const DEFAULT_POOL_MULTIPLIER = 3; // "fetch 3x limit candidates from each", per spec

/** embed_query — embeds a search query using the same embedding pipeline as indexing. */
export async function embedQuery(query: string): Promise<number[]> {
  return getEmbedding(query);
}

/** vector_search — queries Pinecone with an already-computed embedding. */
export async function vectorSearch(
  queryEmbedding: number[],
  limit = 20
): Promise<Array<SearchResult & { vector_score: number }>> {
  const index = getIndex();
  const response = await index.query({ vector: queryEmbedding, topK: limit, includeMetadata: true });

  return (response.matches ?? []).map((match) => ({
    id: match.id,
    text: typeof match.metadata?.text === "string" ? match.metadata.text : "",
    metadata: (match.metadata ?? {}) as Record<string, unknown>,
    vector_score: match.score ?? 0,
  }));
}

/** keyword_search — queries the BM25 index. */
export function keywordSearch(query: string, limit = 20): Array<SearchResult & { bm25_score: number }> {
  return bm25Index.search(query, limit).map((r) => ({
    id: r.id,
    text: r.text,
    metadata: r.metadata,
    bm25_score: r.score,
  }));
}

async function runBothSearches(query: string, poolSize: number) {
  const queryEmbedding = await embedQuery(query);
  const [vectorResults, bm25Results] = await Promise.all([
    vectorSearch(queryEmbedding, poolSize),
    Promise.resolve(keywordSearch(query, poolSize)),
  ]);

  const vectorCandidates: RankedCandidate[] = vectorResults.map((r) => ({
    id: r.id,
    text: r.text,
    metadata: r.metadata,
    score: r.vector_score,
  }));
  const bm25Candidates: RankedCandidate[] = bm25Results.map((r) => ({
    id: r.id,
    text: r.text,
    metadata: r.metadata,
    score: r.bm25_score,
  }));

  return { vectorCandidates, bm25Candidates };
}

/**
 * hybrid_search — weighted fusion. Fetches 3x `limit` candidates from
 * each search path before normalizing and combining, so the final ranking
 * has a real pool to work with rather than being capped by whichever
 * search returned fewer raw results.
 */
export async function hybridSearch(
  query: string,
  limit = 10,
  vectorWeight = 0.7,
  bm25Weight = 0.3
): Promise<WeightedResult[]> {
  const poolSize = limit * DEFAULT_POOL_MULTIPLIER;
  const { vectorCandidates, bm25Candidates } = await runBothSearches(query, poolSize);
  return combineWeighted(vectorCandidates, bm25Candidates, vectorWeight, bm25Weight, limit);
}

/** rrf_search — Reciprocal Rank Fusion, using rank position rather than raw scores. */
export async function rrfSearch(query: string, limit = 10, k = 60): Promise<RrfResult[]> {
  const poolSize = limit * DEFAULT_POOL_MULTIPLIER;
  const { vectorCandidates, bm25Candidates } = await runBothSearches(query, poolSize);
  return combineRRF(vectorCandidates, bm25Candidates, k, limit);
}
