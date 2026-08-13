import { createHash } from "node:crypto";
import type { Chunk } from "./types.js";

/**
 * chunk_document — splits text into overlapping chunks.
 *
 * For each chunk, tries to break at the last sentence boundary (the last
 * "." within the chunk's window) if that boundary falls past 50% of
 * chunk_size — this avoids both mid-sentence cuts and chunks that get
 * chopped down to near-nothing by a period that appears too early.
 *
 * Progress is guaranteed to be monotonic even for pathological inputs
 * (e.g. overlap close to chunk_size): if advancing by `overlap` wouldn't
 * move past the current position, the next chunk starts immediately after
 * the current one instead (no overlap for that one step) rather than
 * looping forever.
 */
export function chunkDocument(text: string, chunkSize = 500, overlap = 100): Chunk[] {
  if (chunkSize <= 0) throw new Error("chunk_size must be positive");
  if (overlap < 0) throw new Error("overlap must not be negative");
  if (overlap >= chunkSize) throw new Error("overlap must be smaller than chunk_size");
  if (text.length === 0) return [];

  const chunks: Chunk[] = [];
  let start = 0;
  let chunkIndex = 0;

  while (start < text.length) {
    let end = Math.min(start + chunkSize, text.length);

    if (end < text.length) {
      const window = text.slice(start, end);
      const lastPeriod = window.lastIndexOf(".");
      if (lastPeriod !== -1 && lastPeriod > chunkSize * 0.5) {
        end = start + lastPeriod + 1;
      }
    }

    const chunkText = text.slice(start, end);
    chunks.push({
      id: createHash("md5").update(chunkText).digest("hex"),
      text: chunkText,
      chunk_index: chunkIndex,
      start,
      end,
    });

    chunkIndex++;
    if (end >= text.length) break;

    const nextStart = end - overlap;
    start = nextStart > start ? nextStart : end;
  }

  return chunks;
}
