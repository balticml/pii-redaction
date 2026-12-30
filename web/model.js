/* Loading the tagger with transformers.js, on the device that suits this browser, and running it
   on a whole text: words, windows, one batch, decoded spans. */

import { DEFAULTS } from "./config.js";
import { decode, features, TAGS, wordScores } from "./tagging.js";
import { pieces, splitWords } from "./words.js";

/**
 * @typedef {{ userAgent?: string, userAgentData?: { mobile?: boolean }, maxTouchPoints?: number }} DeviceInfo
 * @typedef {{ status: string, file?: string, loaded?: number, total?: number }} ProgressEvent
 * @typedef {(line: string) => void} Log
 * @typedef {import("./rules.js").Span} Span
 * @typedef {{ tag: (text: string) => Promise<Span[]> }} Tagger
 */

/** @returns {DeviceInfo} */
const thisDevice = () => (typeof navigator === "undefined" ? {} : navigator);

/**
 * Phones and tablets, by user agent (Brave reports a random `deviceMemory` on computers).
 * @param {DeviceInfo} [nav]
 * @returns {boolean}
 */
export function isConstrained(nav = thisDevice()) {
  return Boolean(nav.userAgentData?.mobile ?? /Mobi|Android|iPhone|iPad/i.test(nav.userAgent ?? ""));
}

/**
 * Safari and every browser on iOS.
 * @param {DeviceInfo} [nav]
 * @returns {boolean}
 */
export function isWebKit(nav = thisDevice()) {
  const ua = nav.userAgent ?? "";
  const ios = /iPhone|iPad|iPod/.test(ua) || (/Macintosh/.test(ua) && (nav.maxTouchPoints ?? 0) > 1);
  return ios || (/AppleWebKit/.test(ua) && !/Chrome|Chromium|Edg|OPR|Android/.test(ua));
}

/**
 * WebGPU holds the weights in fp32 on the GPU; phones get WASM (int8 in place), and so does
 * WebKit, where the ONNX Runtime build with WebGPU keeps compiling after inference.
 * @param {"auto" | "webgpu" | "wasm"} preference
 * @param {boolean} hasWebGpu
 * @param {{ constrained?: boolean, webkit?: boolean }} [device]
 * @returns {"webgpu" | "wasm"}
 */
export function pickDevice(preference, hasWebGpu, { constrained = false, webkit = false } = {}) {
  if (preference === "auto") return hasWebGpu && !constrained && !webkit ? "webgpu" : "wasm";
  return preference;
}

/**
 * The windows as one batch: flat int64 arrays, padded to the longest window.
 * @param {import("./tagging.js").Window[]} wins
 * @param {number} pad
 * @returns {{ ids: BigInt64Array, mask: BigInt64Array, width: number }}
 */
export function padBatch(wins, pad) {
  const width = Math.max(...wins.map((w) => w.inputIds.length));
  const ids = new BigInt64Array(wins.length * width).fill(BigInt(pad));
  const mask = new BigInt64Array(wins.length * width);
  wins.forEach((w, k) => {
    w.inputIds.forEach((id, i) => {
      ids[k * width + i] = BigInt(id);
      mask[k * width + i] = 1n;
    });
  });
  return { ids, mask, width };
}

/**
 * The tagger for this browser: WebGPU where pickDevice says so, WASM otherwise or when WebGPU
 * fails to start.
 * @param {Partial<import("./config.js").RedactOptions>} options
 * @param {(p: ProgressEvent) => void} [onProgress]
 * @param {Log} [log]
 * @returns {Promise<Tagger>}
 */
export async function loadTagger(options, onProgress, log = () => {}) {
  const opts = { ...DEFAULTS, ...options };
  log("importing transformers.js");
  const tf = await import(opts.transformersUrl);
  if (opts.localModelPath) {
    tf.env.allowLocalModels = true;
    tf.env.allowRemoteModels = false;
    tf.env.localModelPath = opts.localModelPath;
  }
  const constrained = isConstrained();
  const hasWebGpu = typeof navigator !== "undefined" && Boolean(navigator.gpu);
  let device = pickDevice(opts.device, hasWebGpu, { constrained, webkit: isWebKit() });
  if (opts.threads) tf.env.backends.onnx.wasm.numThreads = opts.threads;
  if (device === "wasm" && opts.wasmBuild === "plain") {
    tf.env.backends.onnx.wasm.wasmPaths = { mjs: `${opts.ortWasmUrl}.mjs`, wasm: `${opts.ortWasmUrl}.wasm` };
  }
  const revision = opts.localModelPath ? "main" : opts.revision;
  const progress_callback = (/** @type {ProgressEvent} */ p) => {
    if (p.status === "initiate" || p.status === "done") log(`${p.status} ${p.file}`);
    onProgress?.(p);
  };
  const tokenizer = await tf.AutoTokenizer.from_pretrained(opts.modelId, { revision, progress_callback });
  const load = (/** @type {string} */ on) =>
    tf.AutoModelForTokenClassification.from_pretrained(opts.modelId, {
      revision,
      dtype: opts.dtype,
      device: on,
      progress_callback,
      ...(constrained ? { session_options: { enableCpuMemArena: false, enableMemPattern: false } } : {}),
    });
  log(`loading ${opts.modelId}@${revision} on ${device}`);
  let model;
  try {
    model = await load(device);
  } catch (err) {
    if (device === "wasm") throw err;
    log(`WebGPU failed: ${/** @type {Error} */ (err).message}`);
    device = "wasm";
    model = await load(device);
  }
  log(`model ready on ${device}`);
  const [bos, eos] = tokenizer.encode("", { add_special_tokens: true });
  const pad = tokenizer.pad_token_id ?? 0;

  /** @param {string} text */
  async function tag(text) {
    const words = splitWords(text);
    if (!words.length) return [];
    const ids = pieces(text, words).map((p) => tokenizer.encode(p, { add_special_tokens: false }));
    const wins = features(ids, opts.maxLength, opts.overlap, bos, eos);
    const { ids: inputIds, mask, width } = padBatch(wins, pad);
    const dims = [wins.length, width];
    const out = await model({
      input_ids: new tf.Tensor("int64", inputIds, dims),
      attention_mask: new tf.Tensor("int64", mask, dims),
    });
    const data = /** @type {Float32Array} */ (out.logits.data);
    const stride = width * TAGS.length;
    const logits = wins.map((_, k) => data.subarray(k * stride, (k + 1) * stride));
    return decode(text, words, wordScores(wins, logits, words.length, TAGS.length));
  }

  return { tag };
}
