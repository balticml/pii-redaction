/* The redaction widget: an example text, one button, black bars over every personal detail.

   import { createRedactWidget } from "./redact-widget.js";
   createRedactWidget(document.querySelector("#demo"));

   The model (names, addresses, dates of birth) runs in the browser through transformers.js;
   identifiers with check digits come from the rules. Nothing typed here leaves the page. */

import { DEFAULTS, LABEL_NAMES, readUrlOptions } from "./config.js";
import { loadTagger } from "./model.js";
import { placeholders, safeText, segments, summary } from "./redact.js";
import { findRules, mergeSpans } from "./rules.js";

/** @typedef {import("./rules.js").Span & { rule: boolean }} Found */

/**
 * @template {keyof HTMLElementTagNameMap} K
 * @param {K} tag
 * @param {string} [className]
 * @param {string} [text]
 * @returns {HTMLElementTagNameMap[K]}
 */
function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

/**
 * @param {string} text
 * @returns {HTMLLabelElement & { input: HTMLInputElement }}
 */
function toggle(text) {
  const label = /** @type {HTMLLabelElement & { input: HTMLInputElement }} */ (el("label", "pr-toggle"));
  const input = el("input");
  input.type = "checkbox";
  label.append(input, ` ${text}`);
  label.input = input;
  return label;
}

/**
 * @param {HTMLElement} root
 * @param {Partial<import("./config.js").RedactOptions>} [options]
 */
export function createRedactWidget(root, options = {}) {
  const urlOpts = options.urlOptions === false ? {} : readUrlOptions(globalThis.location?.search ?? "");
  const opts = { ...DEFAULTS, ...options, ...urlOpts };
  const reduced = globalThis.matchMedia?.("(prefers-reduced-motion: reduce)").matches ?? false;

  const head = el("div", "pr-head");
  const which = el("span", "pr-eyebrow");
  const next = el("button", "pr-next", "Try another example");
  next.type = "button";
  head.append(which, next);

  const input = el("textarea", "pr-input");
  input.rows = 11;
  input.spellcheck = false;
  input.maxLength = opts.maxChars;
  input.setAttribute("aria-label", "Text to redact");

  const actions = el("div", "pr-actions");
  const go = el("button", "pr-go", "Redact");
  go.type = "button";
  const numbered = toggle("Replace with placeholders");
  const showList = toggle("Show what was found");
  actions.append(go, numbered, showList);

  const status = el("p", "pr-status");
  status.setAttribute("aria-live", "polite");

  const result = el("div", "pr-result");
  result.hidden = true;
  const resultHead = el("div", "pr-result-head");
  const heading = el("span", "pr-eyebrow");
  const copy = el("button", "pr-copy");
  copy.type = "button";
  resultHead.append(heading, copy);
  const out = el("div", "pr-out");
  const found = el("table", "pr-found");
  found.hidden = true;
  result.append(resultHead, out, found);

  const debugBox = el("pre", "pr-debug");
  debugBox.hidden = !opts.debug;
  const t0 = performance.now();
  /** @param {string} line */
  const log = (line) => {
    if (!opts.debug) return;
    debugBox.textContent += `${((performance.now() - t0) / 1000).toFixed(1)}s ${line}\n`;
  };

  root.replaceChildren(head, input, actions, status, result, debugBox);

  let example = 0;
  /** @type {Promise<import("./model.js").Tagger> | null} */
  let tagger = null;
  /** @type {{ text: string, spans: Found[], copy: string } | null} */
  let last = null;
  let timer = 0;
  let run = 0;

  function showExample() {
    const ex = opts.examples[example];
    which.textContent = `Example ${example + 1} of ${opts.examples.length} · ${ex.language}`;
    input.value = ex.text;
  }

  function load() {
    if (tagger) return tagger;
    go.disabled = true;
    status.textContent = "Loading the model, once…";
    /** @type {Record<string, { loaded: number, total: number }>} */
    const files = {};
    tagger = loadTagger(
      opts,
      (p) => {
        if (p.status !== "progress" || !p.file || !p.total) return;
        files[p.file] = { loaded: p.loaded ?? 0, total: p.total };
        const all = Object.values(files);
        const done = all.reduce((s, f) => s + f.loaded, 0);
        const total = all.reduce((s, f) => s + f.total, 0);
        status.textContent = `Loading the model, once: ${Math.round(done / 1e6)} of ${Math.round(total / 1e6)} MB`;
      },
      log,
    );
    tagger.then(
      () => (go.disabled = false),
      (err) => {
        status.textContent = "The model could not load in this browser. The rules alone still find numbers.";
        log(`load failed: ${err.message}`);
        go.disabled = false;
      },
    );
    return tagger;
  }

  /** @param {boolean} animate */
  async function redact(animate) {
    const id = ++run;
    const text = input.value;
    let spans;
    let modelOk = true;
    let start = performance.now();
    try {
      const t = await load();
      start = performance.now(); // the time to redact, not the one-off download
      const byModel = await t.tag(text);
      spans = mergeSpans(byModel, findRules(text));
    } catch (err) {
      log(`model failed: ${/** @type {Error} */ (err).message}`);
      modelOk = false;
      spans = mergeSpans([], findRules(text));
    }
    if (id !== run) return; // a newer run started while this one waited
    const words = summary({ modelOk, count: spans.length, ms: Math.round(performance.now() - start) });
    last = { text, spans, copy: words.copy };
    heading.textContent = words.heading;
    status.textContent = words.status;
    copy.textContent = words.copy;
    render(animate && !reduced);
  }

  /** @param {boolean} animate */
  function render(animate) {
    if (!last) return;
    const { text, spans } = last;
    const names = placeholders(text, spans);
    const nodes = segments(text, spans).map((seg) => {
      if (!seg.span) return document.createTextNode(seg.text);
      const label = LABEL_NAMES[seg.span.label] ?? seg.span.label;
      if (numbered.input.checked) return el("span", "pr-ph", names[seg.index ?? 0]);
      const bar = el("mark", animate ? "pr-bar" : "pr-bar on");
      const original = el("span", "", seg.text);
      original.setAttribute("aria-hidden", "true");
      bar.append(original, el("span", "pr-tag", label), el("span", "sr-only", `${label} hidden`));
      return bar;
    });
    out.replaceChildren(...nodes);
    result.hidden = false;
    if (animate) {
      out.querySelectorAll(".pr-bar").forEach((bar, i) => {
        globalThis.setTimeout(() => bar.classList.add("on"), 120 + i * opts.staggerMs);
      });
    }
    renderFound(text, spans, names);
  }

  /**
   * @param {string} text
   * @param {Found[]} spans
   * @param {string[]} names
   */
  function renderFound(text, spans, names) {
    found.hidden = !showList.input.checked || !spans.length;
    const headRow = el("tr");
    for (const h of ["Detail", "Found by", "Text", "Placeholder"]) headRow.append(el("th", "", h));
    const rows = spans.map((s, i) => {
      const row = el("tr");
      row.append(
        el("td", "", LABEL_NAMES[s.label] ?? s.label),
        el("td", "", s.rule ? "rule" : "model"),
        el("td", "pr-found-text", text.slice(s.start, s.end)),
        el("td", "pr-found-ph", names[i]),
      );
      return row;
    });
    const thead = el("thead");
    thead.append(headRow);
    const tbody = el("tbody");
    tbody.append(...rows);
    found.replaceChildren(thead, tbody);
  }

  next.addEventListener("click", () => {
    example = (example + 1) % opts.examples.length;
    showExample();
    if (last) redact(true);
  });
  go.addEventListener("click", () => redact(true));
  input.addEventListener("input", () => {
    if (!last) return;
    globalThis.clearTimeout(timer);
    timer = globalThis.setTimeout(() => redact(false), opts.debounceMs);
  });
  numbered.input.addEventListener("change", () => render(false));
  showList.input.addEventListener("change", () => render(false));
  copy.addEventListener("click", async () => {
    if (!last) return;
    try {
      await navigator.clipboard.writeText(safeText(last.text, last.spans, numbered.input.checked));
      copy.textContent = "Copied";
    } catch {
      copy.textContent = "Copy failed";
    }
    globalThis.setTimeout(() => (copy.textContent = last?.copy ?? ""), 1600);
  });

  showExample();
  return { redact, load };
}
