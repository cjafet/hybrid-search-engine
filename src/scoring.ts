export interface RankedCandidate {
  id: string;
  text: string;
  metadata: Record<string, unknown>;
  score: number;
}

export interface WeightedResult {
  id: string;
  text: string;
  metadata: Record<string, unknown>;
  hybrid_score: number;
  vector_score: number;
  bm25_score: number;
}

export interface RrfResult {
  id: string;
  text: string;
  metadata: Record<string, unknown>;
  rrf_score: number;
}

/**
 * Min-max normalization to [0, 1]. When max === min (including the
 * single-candidate case), the range is treated as 1.0 rather than divided
 * by zero — so a degenerate score set normalizes every entry to 0, the
 * literal result of (score - min) / 1 when score === min.
 */
export function minMaxNormalize(scores: Map<string, number>): Map<string, number> {
  const values = [...scores.values()];
  const result = new Map<string, number>();
  if (values.length === 0) return result;

  const min = Math.min(...values);
  const max = Math.max(...values);
  const range = max === min ? 1.0 : max - min;

  for (const [id, v] of scores) {
    result.set(id, (v - min) / range);
  }
  return result;
}

/**
 * Weighted fusion: normalize each score set independently, then combine
 * as vector_weight * norm_vector + bm25_weight * norm_bm25. A candidate
 * found by only one of the two searches still gets scored — its missing
 * side contributes 0 rather than excluding the candidate — so e.g. a
 * strong keyword-only match can still surface even with zero vector
 * signal, just weighted down accordingly.
 */
export function combineWeighted(
  vectorResults: RankedCandidate[],
  bm25Results: RankedCandidate[],
  vectorWeight: number,
  bm25Weight: number,
  limit: number
): WeightedResult[] {
  const vectorScores = new Map(vectorResults.map((r) => [r.id, r.score]));
  const bm25Scores = new Map(bm25Results.map((r) => [r.id, r.score]));
  const normVector = minMaxNormalize(vectorScores);
  const normBm25 = minMaxNormalize(bm25Scores);

  const byId = new Map<string, RankedCandidate>();
  for (const r of vectorResults) byId.set(r.id, r);
  for (const r of bm25Results) if (!byId.has(r.id)) byId.set(r.id, r);

  const merged: WeightedResult[] = [...byId.entries()].map(([id, row]) => {
    const normV = normVector.get(id) ?? 0;
    const normB = normBm25.get(id) ?? 0;
    return {
      id,
      text: row.text,
      metadata: row.metadata,
      vector_score: vectorScores.get(id) ?? 0,
      bm25_score: bm25Scores.get(id) ?? 0,
      hybrid_score: vectorWeight * normV + bm25Weight * normB,
    };
  });

  merged.sort((a, b) => b.hybrid_score - a.hybrid_score);
  return merged.slice(0, limit);
}

/**
 * Reciprocal Rank Fusion: uses only each list's rank positions, not raw
 * scores, so it's robust when the two score distributions aren't
 * comparable (cosine similarity vs. BM25's unbounded scale). A candidate
 * appearing in both lists gets both contributions summed, which is what
 * lets RRF reward items both methods agree on.
 */
export function combineRRF(
  vectorResults: RankedCandidate[],
  bm25Results: RankedCandidate[],
  k: number,
  limit: number
): RrfResult[] {
  const scores = new Map<string, number>();
  const byId = new Map<string, RankedCandidate>();

  vectorResults.forEach((r, rank) => {
    scores.set(r.id, (scores.get(r.id) ?? 0) + 1 / (k + rank + 1));
    byId.set(r.id, r);
  });
  bm25Results.forEach((r, rank) => {
    scores.set(r.id, (scores.get(r.id) ?? 0) + 1 / (k + rank + 1));
    if (!byId.has(r.id)) byId.set(r.id, r);
  });

  const merged: RrfResult[] = [...scores.entries()].map(([id, rrf_score]) => {
    const row = byId.get(id)!;
    return { id, text: row.text, metadata: row.metadata, rrf_score };
  });

  merged.sort((a, b) => b.rrf_score - a.rrf_score);
  return merged.slice(0, limit);
}
