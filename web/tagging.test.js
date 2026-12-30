import assert from "node:assert/strict";
import { test } from "node:test";

import { decode, features, TAGS, wordScores } from "./tagging.js";
import { splitWords } from "./words.js";

/** One-hot scores for a list of tags. */
const scores = (tags) =>
  tags.map((t) => {
    const row = new Float32Array(TAGS.length);
    row[TAGS.indexOf(t)] = 1;
    return row;
  });

test("B and I words become one span; a new B starts another", () => {
  const text = "Anna Nowak and Jan";
  const spans = decode(text, splitWords(text), scores(["B-NAME", "I-NAME", "O", "B-NAME"]));
  assert.deepEqual(
    spans.map((s) => text.slice(s.start, s.end)),
    ["Anna Nowak", "Jan"],
  );
});

test("an I without its B starts a span, a label change splits", () => {
  const text = "x 12 street";
  const spans = decode(text, splitWords(text), scores(["O", "I-ADDRESS", "I-NAME"]));
  assert.deepEqual(
    spans.map((s) => s.label),
    ["ADDRESS", "NAME"],
  );
});

test("punctuation at the ends of a span is dropped, a span of punctuation only too", () => {
  const text = ", Anna . -";
  const spans = decode(text, splitWords(text), scores(["B-NAME", "I-NAME", "I-NAME", "B-CARD"]));
  assert.deepEqual(
    spans.map((s) => text.slice(s.start, s.end)),
    ["Anna"],
  );
});

test("windows wrap the words in the special tokens and point at each word's first token", () => {
  const [w] = features([[5, 6], [7], [8, 9, 10]], 16, 2, 2, 1);
  assert.deepEqual(w.inputIds, [2, 5, 6, 7, 8, 9, 10, 1]);
  assert.deepEqual(w.wordTokens, [1, 3, 4]);
});

test("a word in two windows gets the mean of its scores", () => {
  const wins = [
    { firstWord: 0, inputIds: [], wordTokens: [1, 2] },
    { firstWord: 1, inputIds: [], wordTokens: [1] },
  ];
  const n = TAGS.length;
  const a = new Float32Array(3 * n);
  const b = new Float32Array(2 * n);
  a[2 * n] = 2; // word 1, tag O, window 0
  b[1 * n] = 4; // word 1, tag O, window 1
  const out = wordScores(wins, [a, b], 2, n);
  assert.equal(out[1][0], 3);
});
