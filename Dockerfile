# No native addons in this project (BM25 is pure JS, Pinecone/Gemini are
# plain HTTP clients) — a single stage is enough.
FROM node:20-slim

WORKDIR /app

COPY package*.json ./
RUN npm install

COPY tsconfig.json ./
COPY src ./src
RUN npm run build && npm prune --omit=dev

ENV PORT=8000
# Ollama does not run in this container. Deploy with EMBEDDING_PROVIDER=gemini
# (set in the dashboard) — see README's "A note on Ollama and deployment".
ENV EMBEDDING_PROVIDER=gemini

EXPOSE 8000
CMD ["node", "dist/index.js"]
