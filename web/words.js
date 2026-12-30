/* Words: the unit the tagger labels, split as in src/pii_redaction/words.py. A word is a run of
   letters and digits or one other character; each is tokenized with the whitespace before it, so
   every token belongs to one word and its offsets are known. tests/words_cases.json keeps the
   two in step. */

/** @typedef {{ start: number, end: number }} Word */

const WORD = /[\p{L}\p{N}]+|[^\p{L}\p{N}_\s]|_/gu;

/**
 * @param {string} text
 * @returns {Word[]}
 */
export function splitWords(text) {
  return [...text.matchAll(WORD)].map((m) => ({ start: m.index ?? 0, end: (m.index ?? 0) + m[0].length }));
}

/**
 * Each word with the whitespace before it: what the tokenizer sees for that word.
 * @param {string} text
 * @param {Word[]} words
 * @returns {string[]}
 */
export function pieces(text, words) {
  let prev = 0;
  return words.map((w) => {
    const piece = text.slice(prev, w.end);
    prev = w.end;
    return piece;
  });
}

/**
 * Word ranges [a, b) whose tokens fit in `budget`, each starting `overlap` words before the
 * previous one ended; a single word longer than the budget gets a window of its own.
 * @param {number[]} nTokens tokens per word
 * @param {number} budget
 * @param {number} overlap
 * @returns {[number, number][]}
 */
export function windows(nTokens, budget, overlap) {
  /** @type {[number, number][]} */
  const out = [];
  let a = 0;
  while (a < nTokens.length) {
    let b = a;
    let used = 0;
    while (b < nTokens.length && (b === a || used + nTokens[b] <= budget)) used += nTokens[b++];
    out.push([a, b]);
    if (b === nTokens.length) break;
    a = Math.max(a + 1, b - overlap);
    // the next window must reach past b
    while (a < b && nTokens.slice(a, b + 1).reduce((s, n) => s + n, 0) > budget) a++;
  }
  return out;
}
