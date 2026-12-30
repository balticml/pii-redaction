// The widget's own code (web/model.js) on the messages of an export's parity.json, in Node,
// compared span by span with what Python found (export.py). Needs transformers.js for Node:
//
//   npm install --prefix <dir> @huggingface/transformers@4.3.1
//   node scripts/js-parity.mjs artifacts/mmbert-small-pii-redaction <dir>
import { readFileSync } from "node:fs";
import { basename, dirname, resolve } from "node:path";
import { pathToFileURL } from "node:url";

const [exportDir, prefix] = process.argv.slice(2);
if (!exportDir || !prefix) {
  console.error("usage: node scripts/js-parity.mjs <export dir> <npm prefix with @huggingface/transformers>");
  process.exit(2);
}
const { loadTagger } = await import(new URL("../web/model.js", import.meta.url).href);
const transformersUrl = pathToFileURL(
  resolve(prefix, "node_modules/@huggingface/transformers/dist/transformers.node.mjs"),
).href;
const tagger = await loadTagger({
  transformersUrl,
  localModelPath: `${dirname(resolve(exportDir))}/`,
  modelId: basename(resolve(exportDir)),
  device: /** @type {any} */ ("cpu"),
});
const cases = JSON.parse(readFileSync(resolve(exportDir, "parity.json"), "utf-8"));
let same = 0;
for (const c of cases) {
  const got = (await tagger.tag(c.text)).map((s) => [s.start, s.end, s.label]);
  if (JSON.stringify(got) === JSON.stringify(c.spans)) same++;
  else console.log("differs:", c.text.slice(0, 60).replace(/\n/g, " "), got, c.spans);
}
console.log(`${same} of ${cases.length} texts: the same spans as Python`);
process.exitCode = same === cases.length ? 0 : 1;
