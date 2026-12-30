/* Model windows and the BIO decoding, as in src/pii_redaction/tagging.py and predict.py. */

import { LABELS } from "./rules.js";
import { windows } from "./words.js";

/** @typedef {import("./rules.js").Span} Span */
/** @typedef {import("./words.js").Word} Word */
/** @typedef {{ firstWord: number, inputIds: number[], wordTokens: number[] }} Window */

export const TAGS = ["O", ...LABELS.flatMap((l) => [`B-${l}`, `I-${l}`])];

/**
 * The windows of one text: whole words, at most `maxLength` tokens with the two special tokens;
 * a single word longer than that is cut. `wordTokens` is each word's first token, -1 if none.
 * @param {number[][]} ids token ids per word
 * @param {number} maxLength
 * @param {number} overlap
 * @param {number} bos
 * @param {number} eos
 * @returns {Window[]}
 */
export function features(ids, maxLength, overlap, bos, eos) {
  return windows(
    ids.map((t) => t.length),
    maxLength - 2,
    overlap,
  ).map(([a, b]) => {
    const inputIds = [bos];
    const wordTokens = [];
    for (let i = a; i < b; i++) {
      const piece = ids[i].slice(0, Math.max(0, maxLength - 1 - inputIds.length));
      wordTokens.push(piece.length ? inputIds.length : -1);
      inputIds.push(...piece);
    }
    inputIds.push(eos);
    return { firstWord: a, inputIds, wordTokens };
  });
}

/**
 * Each word's first-token logits, averaged over the windows it is in; [nWords][nTags].
 * @param {Window[]} wins
 * @param {Float32Array[]} logits per window, [seq * nTags] flat
 * @param {number} nWords
 * @param {number} nTags
 * @returns {Float32Array[]}
 */
export function wordScores(wins, logits, nWords, nTags) {
  const total = Array.from({ length: nWords }, () => new Float32Array(nTags));
  const seen = new Float32Array(nWords);
  wins.forEach((w, k) => {
    w.wordTokens.forEach((pos, i) => {
      if (pos < 0) return;
      const row = total[w.firstWord + i];
      for (let t = 0; t < nTags; t++) row[t] += logits[k][pos * nTags + t];
      seen[w.firstWord + i] += 1;
    });
  });
  total.forEach((row, i) => row.forEach((v, t) => (row[t] = v / Math.max(seen[i], 1))));
  return total;
}

const ALNUM_WORD = /^[\p{L}\p{N}]+$/u;

/**
 * @param {Float32Array} row
 * @returns {number} the index of the largest value, the first one on a tie
 */
function argmax(row) {
  let best = 0;
  for (let t = 1; t < row.length; t++) if (row[t] > row[best]) best = t;
  return best;
}

/**
 * Spans from per-word tag scores; an I- without its B- starts a span. Punctuation at either end
 * of a span is left out and a span of punctuation only is dropped.
 * @param {string} text
 * @param {Word[]} words
 * @param {Float32Array[]} scores
 * @returns {Span[]}
 */
export function decode(text, words, scores) {
  /** @type {[number, number, string][]} first word, last word, label */
  const runs = [];
  scores.forEach((row, i) => {
    const tag = TAGS[argmax(row)];
    if (tag === "O") return;
    const label = tag.slice(2);
    const last = runs.at(-1);
    if (tag.startsWith("I-") && last && last[2] === label && last[1] === i - 1) last[1] = i;
    else runs.push([i, i, label]);
  });
  return runs.flatMap(([a, b, label]) => {
    const kept = words.slice(a, b + 1).filter((w) => ALNUM_WORD.test(text.slice(w.start, w.end)));
    return kept.length ? [{ start: kept[0].start, end: kept.at(-1)?.end ?? kept[0].end, label }] : [];
  });
}
