import assert from "node:assert/strict";
import { test } from "node:test";

import { DEFAULTS, readUrlOptions } from "./config.js";
import { findRules } from "./rules.js";

test("only valid support switches are read", () => {
  assert.deepEqual(readUrlOptions("?debug&device=wasm&threads=2&wasm=bundled"), {
    debug: true,
    device: "wasm",
    threads: 2,
    wasmBuild: "bundled",
  });
  assert.deepEqual(readUrlOptions("?device=cuda&threads=99"), {});
});

test("every example has at least one identifier with valid check digits", () => {
  for (const ex of DEFAULTS.examples) assert.ok(findRules(ex.text).length > 0, ex.language);
});
