import { BM25Index } from "./bm25.js";

// A single in-memory BM25 index shared across the process. Unlike Pinecone,
// this does NOT persist — it rebuilds from nothing on every restart. See
// README for what that means in practice and what production alternatives
// look like.
export const bm25Index = new BM25Index();
