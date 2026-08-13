import "dotenv/config";
import { serve } from "@hono/node-server";
import { app } from "./server.js";
import { setupPineconeIndex } from "./pinecone.js";

async function main() {
  try {
    await setupPineconeIndex();
    console.error("Pinecone index ready.");
  } catch (err) {
    console.error(
      "WARNING: could not set up the Pinecone index at startup:",
      err instanceof Error ? err.message : err
    );
    console.error(
      "The server will still start (GET /health will work), but /index and /search will fail until PINECONE_API_KEY is set correctly."
    );
  }

  const port = Number(process.env.PORT) || 8000;

  serve({ fetch: app.fetch, port }, (info) => {
    console.error(`Hybrid search API listening on http://localhost:${info.port}`);

    if (!process.env.PINECONE_API_KEY) {
      console.error("WARNING: PINECONE_API_KEY is not set.");
    }

    const provider = (process.env.EMBEDDING_PROVIDER || "ollama").toLowerCase();
    if (provider === "ollama") {
      const url = process.env.OLLAMA_URL || "http://localhost:11434/api/embeddings";
      console.error(
        `Using Ollama for embeddings at ${url} — make sure \`ollama serve\` is running and ` +
          "you've run `ollama pull all-minilm`. Set EMBEDDING_PROVIDER=gemini for deployment " +
          "(Ollama won't run on Railway/Render as-is) — see README for the dimension caveat."
      );
    } else {
      console.error("Using Gemini's hosted text-embedding-004 for embeddings (768 dims).");
    }

    if (!process.env.GOOGLE_API_KEY) {
      console.error(
        "WARNING: GOOGLE_API_KEY is not set — contextual retrieval (and EMBEDDING_PROVIDER=gemini) will fail."
      );
    }
  });
}

main();
