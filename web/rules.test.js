import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

import { cardValid, findRules, ibanValid, mergeSpans, peselValid, phoneValid } from "./rules.js";

const cases = JSON.parse(readFileSync(new URL("../tests/rules_cases.json", import.meta.url), "utf-8"));
const asTuples = (spans) => spans.map((s) => [s.start, s.end, s.label]);

test("the rules find what the Python rules find, case by case", () => {
  for (const c of cases.find) assert.deepEqual(asTuples(findRules(c.text)), c.spans, c.text);
});

test("merging the model's spans with the rules' matches Python", () => {
  for (const c of cases.merge) {
    const span = ([start, end, label]) => ({ start, end, label });
    assert.deepEqual(asTuples(mergeSpans(c.model.map(span), c.rules.map(span))), c.merged);
  }
});

test("merged spans say whether a rule found them", () => {
  const [a, b] = mergeSpans([{ start: 0, end: 4, label: "NAME" }], [{ start: 10, end: 20, label: "IBAN" }]);
  assert.equal(a.rule, false);
  assert.equal(b.rule, true);
});

test("check digits: one changed digit fails", () => {
  assert.ok(ibanValid("PL61109010140000071219812874"));
  assert.ok(!ibanValid("PL61109010140000071219812875"));
  assert.ok(cardValid("4970101234567893"));
  assert.ok(!cardValid("4970101234567894"));
  assert.ok(peselValid("54031263758"));
  assert.ok(!peselValid("54031263759"));
});

test("phone numbers need a phone's shape, order numbers and dates stay out", () => {
  for (const p of ["+48 501 234 567", "604 118 273", "(58) 341 22 07", "07.62.18.44.03", "0171 4492018"]) {
    assert.ok(phoneValid(p), p);
  }
  for (const p of ["506-690-743", "2026/11/4471", "12.03.1985", "304-5521877"]) assert.ok(!phoneValid(p), p);
});
