import { GoogleGenerativeAI } from "@google/generative-ai";
import { mapWithConcurrency } from "./util.js";

const OLLAMA_TIMEOUT_MS = 30_000;
const EMBED_CONCURRENCY = 8;

/**
 * get_embedding — converts text to a float vector.
 *
 * Two providers, chosen via EMBEDDING_PROVIDER:
 *
 *  - "ollama" (default, matches the lab spec): calls a local Ollama server
 *    running the all-minilm model. Requires `ollama serve` running and
 *    `ollama pull all-minilm` done beforehand. Produces 384-dim vectors —
 *    matching the Pinecone index's configured dimension.
 *
 *  - "gemini": calls Gemini's hosted text-embedding-004 model instead — no
 *    local process to run. Exists for the same reason as in the memory-
 *    agent lab: Ollama can't run on Railway/Render as a plain Node
 *    service, which conflicts with this lab's own "Deployed to Railway or
 *    Render" deliverable if you stick with Ollama. NOTE: text-embedding-004
 *    produces 768-dim vectors, not 384 — if you deploy with this provider,
 *    the Pinecone index dimension must be created as 768 to match (see
 *    README).
 */
export async function getEmbedding(text: string): Promise<number[]> {
  const provider = (process.env.EMBEDDING_PROVIDER || "ollama").toLowerCase();
  if (provider === "gemini") return getGeminiEmbedding(text);
  return getOllamaEmbedding(text);
}

/**
 * get_embeddings_batch — embeds a batch of texts. Both providers only
 * accept one text per request, so this fans requests out with limited
 * concurrency rather than looping fully sequentially (per the lab's own
 * "Ollama processes one text at a time, so loop through" hint — this is
 * that loop, just not fully serial).
 */
export async function getEmbeddingsBatch(texts: string[]): Promise<number[][]> {
  return mapWithConcurrency(texts, EMBED_CONCURRENCY, (t) => getEmbedding(t));
}

async function getOllamaEmbedding(text: string): Promise<number[]> {
  const url = process.env.OLLAMA_URL || "http://localhost:11434/api/embeddings";

  let res: Response;
  try {
    res = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model: "all-minilm", prompt: text }),
      signal: AbortSignal.timeout(OLLAMA_TIMEOUT_MS),
    });
  } catch (err) {
    throw new Error(
      `Could not reach Ollama at ${url}. Is \`ollama serve\` running and have you run \`ollama pull all-minilm\`? ` +
        `(${err instanceof Error ? err.message : String(err)})`
    );
  }

  if (!res.ok) {
    throw new Error(`Ollama embeddings request failed: ${res.status} ${res.statusText}`);
  }

  const data = (await res.json()) as { embedding?: number[] };
  if (!Array.isArray(data.embedding)) {
    throw new Error("Ollama response did not include an 'embedding' array");
  }
  return data.embedding;
}

async function getGeminiEmbedding(text: string): Promise<number[]> {
  const apiKey = process.env.GOOGLE_API_KEY;
  if (!apiKey) {
    throw new Error("GOOGLE_API_KEY is required when EMBEDDING_PROVIDER=gemini");
  }
  const genAI = new GoogleGenerativeAI(apiKey);
  const model = genAI.getGenerativeModel({ model: "text-embedding-004" });
  const result = await model.embedContent(text);
  return result.embedding.values;
}
