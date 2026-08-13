export interface Chunk {
  id: string;
  text: string;
  chunk_index: number;
  start: number;
  end: number;
}

export interface ChunkMetadata {
  [key: string]: string | number | boolean;
  doc_id: string;
  title: string;
  text: string;
  chunk_index: number;
  contextual: boolean;
}

export interface IndexStats {
  doc_id: string;
  chunks_indexed: number;
  total_chars: number;
}

export interface SearchResult {
  id: string;
  text: string;
  metadata: Record<string, unknown>;
}
