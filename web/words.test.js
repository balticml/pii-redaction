import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

import { pieces, splitWords, windows } from "./words.js";

const cases = JSON.parse(readFileSync(new URL("../tests/words_cases.json", import.meta.url), "utf-8"));

test("words and their pieces match Python, case by case", () => {
  for (const c of cases.split) {
    const words = splitWords(c.text);
    assert.deepEqual(
      words.map((w) => [w.start, w.end]),
      c.words,
      c.text,
    );
    assert.deepEqual(pieces(c.text, words), c.pieces);
  }
});

test("windows match Python", () => {
  for (const c of cases.windows) assert.deepEqual(windows(c.n_tokens, c.budget, c.overlap), c.windows);
});
