/* What the redacted text looks like: pieces to render, numbered placeholders, the text to copy,
   and the words around it. */

/** @typedef {import("./rules.js").Span} Span */
/** @typedef {{ text: string, span?: Span, index?: number }} Segment */

/**
 * The text cut at every span, in order; a piece with `span` is a detail, `index` its position.
 * @param {string} text
 * @param {Span[]} spans sorted, not overlapping
 * @returns {Segment[]}
 */
export function segments(text, spans) {
  /** @type {Segment[]} */
  const out = [];
  let pos = 0;
  spans.forEach((span, index) => {
    if (span.start > pos) out.push({ text: text.slice(pos, span.start) });
    out.push({ text: text.slice(span.start, span.end), span, index });
    pos = span.end;
  });
  if (pos < text.length) out.push({ text: text.slice(pos) });
  return out;
}

const key = (/** @type {string} */ s) => s.toLowerCase().replace(/\s+/g, " ").trim();

/**
 * One placeholder per span, `[NAME_1]`, `[IBAN_1]` …: numbered per label in order of
 * appearance, the same detail written twice gets the same number.
 * @param {string} text
 * @param {Span[]} spans
 * @returns {string[]}
 */
export function placeholders(text, spans) {
  /** @type {Map<string, string>} */
  const seen = new Map();
  /** @type {Record<string, number>} */
  const count = {};
  return spans.map((s) => {
    const k = `${s.label}\u0000${key(text.slice(s.start, s.end))}`;
    if (!seen.has(k)) {
      count[s.label] = (count[s.label] ?? 0) + 1;
      seen.set(k, `[${s.label}_${count[s.label]}]`);
    }
    return /** @type {string} */ (seen.get(k));
  });
}

/**
 * The text with every detail replaced: numbered placeholders, or the bare label.
 * @param {string} text
 * @param {Span[]} spans
 * @param {boolean} numbered
 * @returns {string}
 */
export function safeText(text, spans, numbered) {
  const names = placeholders(text, spans);
  return segments(text, spans)
    .map((seg) => (seg.span ? (numbered ? names[seg.index ?? 0] : `[${seg.span.label}]`) : seg.text))
    .join("");
}

/**
 * The words around a result. Without the model only the rules ran: the text is not safe, and the
 * heading, the status and the copy button all say so.
 * @param {{ modelOk: boolean, count: number, ms: number }} state details found, time to find them
 * @returns {{ heading: string, status: string, copy: string }}
 */
export function summary({ modelOk, count, ms }) {
  if (!modelOk) {
    return {
      heading: "Checked by the rules only",
      status: `Names, addresses and birth dates were not checked: the model could not run in this browser. Found by the rules alone: ${count}.`,
      copy: "Copy text",
    };
  }
  return {
    heading: "Safe to paste into any AI tool",
    status: count
      ? `Found ${count} personal detail${count === 1 ? "" : "s"} in ${ms} ms, in your browser.`
      : "No personal details found.",
    copy: "Copy safe text",
  };
}
