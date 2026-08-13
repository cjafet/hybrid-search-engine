import { Pinecone, type Index } from "@pinecone-database/pinecone";
import type { ChunkMetadata } from "./types.js";

const INDEX_NAME = process.env.PINECONE_INDEX_NAME || "hybrid-search-lab";
const DIMENSION = Number(process.env.PINECONE_DIMENSION) || 384;
const CLOUD = process.env.PINECONE_CLOUD || "aws";
const REGION = process.env.PINECONE_REGION || "us-east-1";

let client: Pinecone | undefined;
let indexHandle: Index<ChunkMetadata> | undefined;

function getClient(): Pinecone {
  if (!client) {
    const apiKey = process.env.PINECONE_API_KEY;
    if (!apiKey) {
      throw new Error(
        "PINECONE_API_KEY is not set. Get a free-tier key at https://app.pinecone.io and set it in .env"
      );
    }
    client = new Pinecone({ apiKey });
  }
  return client;
}

/**
 * setup_pinecone_index — creates the `hybrid-search-lab` index (384 dims,
 * cosine, serverless on AWS us-east-1) if it doesn't already exist, waits
 * for it to be ready, and returns a handle for use by indexing/search.
 * Safe to call more than once — checks list_indexes first.
 */
export async function setupPineconeIndex(): Promise<Index<ChunkMetadata>> {
  const pc = getClient();

  const existing = await pc.listIndexes();
  const alreadyExists = (existing.indexes ?? []).some((i) => i.name === INDEX_NAME);

  if (!alreadyExists) {
    await pc.createIndex({
      name: INDEX_NAME,
      dimension: DIMENSION,
      metric: "cosine",
      spec: { serverless: { cloud: CLOUD, region: REGION } },
      waitUntilReady: true,
    });
  }

  indexHandle = pc.index<ChunkMetadata>({ name: INDEX_NAME });
  return indexHandle;
}

/** Returns the initialized index handle, or throws if setup hasn't run yet. */
export function getIndex(): Index<ChunkMetadata> {
  if (!indexHandle) {
    throw new Error("Pinecone index not initialized — call setupPineconeIndex() first");
  }
  return indexHandle;
}
