import assert from "node:assert/strict";
import { test } from "node:test";

import { placeholders, safeText, segments, summary } from "./redact.js";

const text = "Anna Nowak wrote to anna@example.com. Regards, anna nowak";
const spans = [
  { start: 0, end: 10, label: "NAME" },
  { start: 20, end: 36, label: "EMAIL" },
  { start: 47, end: 57, label: "NAME" },
];

test("segments cover the text in order", () => {
  assert.equal(
    segments(text, spans)
      .map((s) => s.text)
      .join(""),
    text,
  );
});

test("the same detail written twice gets the same placeholder", () => {
  assert.deepEqual(placeholders(text, spans), ["[NAME_1]", "[EMAIL_1]", "[NAME_1]"]);
});

test("safe text replaces every detail", () => {
  assert.equal(safeText(text, spans, true), "[NAME_1] wrote to [EMAIL_1]. Regards, [NAME_1]");
  assert.equal(safeText(text, spans, false), "[NAME] wrote to [EMAIL]. Regards, [NAME]");
});

test("with the model the result is called safe and the status counts the details", () => {
  assert.deepEqual(summary({ modelOk: true, count: 3, ms: 41 }), {
    heading: "Safe to paste into any AI tool",
    status: "Found 3 personal details in 41 ms, in your browser.",
    copy: "Copy safe text",
  });
  assert.equal(summary({ modelOk: true, count: 1, ms: 9 }).status, "Found 1 personal detail in 9 ms, in your browser.");
  assert.equal(summary({ modelOk: true, count: 0, ms: 9 }).status, "No personal details found.");
});

test("without the model nothing is called safe, whatever the rules found", () => {
  for (const count of [0, 4]) {
    const words = summary({ modelOk: false, count, ms: 2 });
    assert.equal(words.heading, "Checked by the rules only");
    assert.equal(
      words.status,
      `Names, addresses and birth dates were not checked: the model could not run in this browser. Found by the rules alone: ${count}.`,
    );
    assert.ok(!/safe/i.test(Object.values(words).join(" ")));
  }
});
