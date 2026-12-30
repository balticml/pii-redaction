import assert from "node:assert/strict";
import { test } from "node:test";

import { isConstrained, isWebKit, padBatch, pickDevice } from "./model.js";

const IPHONE =
  "Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X) AppleWebKit/605.1.15 Version/18.0 Mobile/15E148 Safari/604.1";
const CHROME =
  "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/141.0.0.0 Safari/537.36";

test("phones are constrained and iOS is WebKit; desktop Chrome is neither", () => {
  assert.ok(isConstrained({ userAgent: IPHONE }));
  assert.ok(isWebKit({ userAgent: IPHONE }));
  assert.ok(!isConstrained({ userAgent: CHROME }));
  assert.ok(!isWebKit({ userAgent: CHROME }));
});

test("auto picks WebGPU only on an unconstrained non-WebKit browser that has it", () => {
  assert.equal(pickDevice("auto", true), "webgpu");
  assert.equal(pickDevice("auto", false), "wasm");
  assert.equal(pickDevice("auto", true, { constrained: true }), "wasm");
  assert.equal(pickDevice("auto", true, { webkit: true }), "wasm");
  assert.equal(pickDevice("wasm", true), "wasm");
});

test("a batch is padded to its longest window and masked", () => {
  const wins = [
    { firstWord: 0, inputIds: [2, 5, 6, 1], wordTokens: [1, 2] },
    { firstWord: 2, inputIds: [2, 7, 1], wordTokens: [1] },
  ];
  const { ids, mask, width } = padBatch(wins, 0);
  assert.equal(width, 4);
  assert.deepEqual([...ids], [2n, 5n, 6n, 1n, 2n, 7n, 1n, 0n]);
  assert.deepEqual([...mask], [1n, 1n, 1n, 1n, 1n, 1n, 1n, 0n]);
});
