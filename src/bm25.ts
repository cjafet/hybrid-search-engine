export interface Bm25SearchResult {
  id: string;
  text: string;
  metadata: Record<string, unknown>;
  score: number;
}

interface StoredDocument {
  text: string;
  termFrequency: Map<string, number>;
  metadata: Record<string, unknown>;
}

const STOP_WORDS = new Set([
  "the", "a", "an", "is", "are", "was", "were", "in", "on", "at", "to", "for",
  "of", "and", "or", "but", "not", "with", "this", "that", "it",
]);

/**
 * BM25Index — in-memory keyword search index.
 *
 * Implemented as an inverted index (term -> docId -> term frequency) rather
 * than the naive "loop every document per query term" approach, so search
 * cost scales with how many documents actually contain each query term,
 * not with the total corpus size.
 */
export class BM25Index {
  private documents = new Map<string, StoredDocument>();
  private docLengths = new Map<string, number>();
  private postings = new Map<string, Map<string, number>>(); // term -> docId -> tf
  private totalDocLength = 0;
  private totalDocs = 0;

  constructor(
    private readonly k1 = 1.5,
    private readonly b = 0.75
  ) {}

  /** Number of documents currently indexed. */
  get size(): number {
    return this.totalDocs;
  }

  /** Lowercases, extracts [a-z0-9]+ tokens, and drops common stop words. */
  static tokenize(text: string): string[] {
    const matches = text.toLowerCase().match(/[a-z0-9]+/g) ?? [];
    return matches.filter((t) => !STOP_WORDS.has(t));
  }

  /**
   * Tokenizes and stores a document, updating term postings and the
   * running average document length. Re-adding an existing doc_id first
   * removes its old postings, so df/avg_doc_length stay correct rather
   * than double-counting on re-index.
   */
  addDocument(docId: string, text: string, metadata: Record<string, unknown> = {}): void {
    if (this.documents.has(docId)) {
      this.removeDocument(docId);
    }

    const tokens = BM25Index.tokenize(text);
    const termFrequency = new Map<string, number>();
    for (const token of tokens) {
      termFrequency.set(token, (termFrequency.get(token) ?? 0) + 1);
    }

    this.documents.set(docId, { text, termFrequency, metadata });
    this.docLengths.set(docId, tokens.length);
    this.totalDocLength += tokens.length;
    this.totalDocs += 1;

    for (const [term, tf] of termFrequency) {
      if (!this.postings.has(term)) this.postings.set(term, new Map());
      this.postings.get(term)!.set(docId, tf);
    }
  }

  private removeDocument(docId: string): void {
    const doc = this.documents.get(docId);
    if (!doc) return;
    this.totalDocLength -= this.docLengths.get(docId) ?? 0;
    this.totalDocs -= 1;
    for (const term of doc.termFrequency.keys()) {
      this.postings.get(term)?.delete(docId);
    }
    this.documents.delete(docId);
    this.docLengths.delete(docId);
  }

  private get avgDocLength(): number {
    return this.totalDocs > 0 ? this.totalDocLength / this.totalDocs : 0;
  }

  /**
   * BM25 scoring: for each query term with a nonzero document frequency,
   * compute IDF and add idf * tf_score to every document containing that
   * term, then sort by total score descending.
   */
  search(query: string, limit = 10): Bm25SearchResult[] {
    const queryTerms = new Set(BM25Index.tokenize(query));
    const scores = new Map<string, number>();
    const avgLen = this.avgDocLength || 1;

    for (const term of queryTerms) {
      const postingsForTerm = this.postings.get(term);
      if (!postingsForTerm || postingsForTerm.size === 0) continue;

      const df = postingsForTerm.size;
      const idf = Math.log((this.totalDocs - df + 0.5) / (df + 0.5) + 1);

      for (const [docId, tf] of postingsForTerm) {
        const docLen = this.docLengths.get(docId) ?? 0;
        const denom = tf + this.k1 * (1 - this.b + (this.b * docLen) / avgLen);
        const tfScore = (tf * (this.k1 + 1)) / denom;
        scores.set(docId, (scores.get(docId) ?? 0) + idf * tfScore);
      }
    }

    const results: Bm25SearchResult[] = [...scores.entries()].map(([id, score]) => {
      const doc = this.documents.get(id)!;
      return { id, text: doc.text, metadata: doc.metadata, score };
    });

    results.sort((a, b) => b.score - a.score);
    return results.slice(0, limit);
  }
}
