/* The widget's options, the example texts and the support switches in the page URL. */

export const TRANSFORMERS_URL = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.1/dist/transformers.min.js";
// The plain CPU build of the ONNX Runtime that transformers.js 4.3.1 bundles: WebKit 26 keeps
// compiling the bundled build after inference until iOS kills the tab (microsoft/onnxruntime#26827).
export const ORT_WASM_URL =
  "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.0-dev.20260914-8d85527a0/dist/ort-wasm-simd-threaded";

/** @type {Record<string, string>} what each label says on its bar */
export const LABEL_NAMES = {
  NAME: "Name",
  ADDRESS: "Address",
  BIRTHDATE: "Birth date",
  EMAIL: "E-mail",
  PHONE: "Phone",
  IBAN: "IBAN",
  CARD: "Card",
  ID: "ID number",
};

/**
 * @typedef {{ language: string, text: string }} Example
 * @typedef {typeof DEFAULTS} RedactOptions
 */

export const DEFAULTS = {
  modelId: "balticml/mmbert-small-pii-redaction",
  revision: "v1.0.0", // a tag on the Hub: the browser cache is keyed by URL, so updates must change it
  transformersUrl: TRANSFORMERS_URL,
  ortWasmUrl: ORT_WASM_URL, // without the extension: .mjs and .wasm
  /** @type {"plain" | "bundled"} ONNX Runtime build when the model runs on WASM */
  wasmBuild: "plain",
  dtype: "q8",
  /** @type {"auto" | "webgpu" | "wasm"} WASM: a 36 MB tagger needs no GPU, and a WebGPU start that
   * fails part-way (seen in headless Chrome) left ONNX Runtime unable to start WASM in the same page */
  device: "wasm",
  /** @type {number | null} WASM threads; null: ONNX Runtime's default */
  threads: null,
  maxLength: 256, // tokens per window, as in training
  overlap: 16, // words shared by consecutive windows
  maxChars: 4000,
  staggerMs: 90, // delay between bars while redacting, so the visitor sees it happen
  debounceMs: 300, // after the first run, a typing pause before the text is redacted again
  debug: false,
  urlOptions: true,
  /** @type {string | null} e.g. "/artifacts/" to load an unpublished export during development */
  localModelPath: null,
  /** @type {Example[]} made up, every detail generated (no real person) */
  examples: [
    {
      language: "English",
      text: `Hi,

I'm writing about order 30-77412: the coffee grinder arrived with a cracked lid. Could you send a replacement to my new address, 27 Orchard Way, Bristol BS7 2QL? If it's easier to refund, my account is GB82 WEST 1234 5698 7654 32.

You can reach me on 07700 900 461 or at lauren.hughes@example.com.

Thanks,
Lauren Hughes`,
    },
    {
      language: "Polski",
      text: `Dzień dobry,

piszę w imieniu taty, Pana Zbigniewa Malinowskiego (PESEL 54031263758). Od 1 grudnia proszę wysyłać rachunki na adres ul. Słowackiego 14/2, 80-257 Gdańsk, a zwrot nadpłaty 212,40 zł przelać na konto PL61 1090 1014 0000 0712 1981 2874.

W razie pytań proszę dzwonić: 601 384 220.

Pozdrawiam
Joanna Malinowska`,
    },
    {
      language: "Deutsch",
      text: `Sehr geehrte Damen und Herren,

mein Sohn Felix Brandt (geb. 14.02.2009) möchte am Schwimmkurs ab 9. Januar teilnehmen. Die Kursgebühr von 85 € zahle ich per Lastschrift von meinem Konto DE89 3704 0044 0532 0130 00.

Rückfragen gerne an +49 171 2290455.

Mit freundlichen Grüßen
Claudia Brandt
Gartenstraße 8, 10115 Berlin`,
    },
    {
      language: "Français",
      text: `Bonjour,

Ma carte 4970 1012 3456 7893 a été débitée deux fois de 64,90 € pour la commande FR-55213. Pouvez-vous rembourser le second paiement ? Je suis Mme Élise Garnier, née le 3 mai 1979, et vous pouvez me joindre au 06 12 48 77 03.

Merci d'avance`,
    },
    {
      language: "Español",
      text: `Hola:

Les escribo para cambiar los datos de mi contrato de luz (n.º 4410-2290). Mi nuevo domicilio es Calle de Alcalá 120, 4º B, 28009 Madrid. Mi DNI es 12345678Z y el titular sigue siendo Andrés Molina Rey.

Pueden contestarme a andres.molina@example.org.

Un saludo`,
    },
    {
      language: "Lietuvių",
      text: `Laba diena,

prašau pakeisti mano kontaktinius duomenis. Naujas adresas: Pylimo g. 21-4, LT-01141 Vilnius, telefonas +370 612 33908. Mano asmens kodas 38703181745, o grąžinimą už užsakymą Nr. 66120 prašau pervesti į sąskaitą LT12 1000 0111 0100 1000.

Ačiū,
Darius Kazlauskas`,
    },
  ],
};

/**
 * The support switches in a query string, only the valid ones present:
 * ?debug, ?device=webgpu|wasm, ?threads=1..8, ?wasm=plain|bundled.
 * @param {string} search e.g. `location.search`
 * @returns {Partial<RedactOptions>}
 */
export function readUrlOptions(search) {
  const q = new URLSearchParams(search);
  /** @type {Partial<RedactOptions>} */
  const out = {};
  if (q.has("debug")) out.debug = true;
  const device = q.get("device");
  if (device === "webgpu" || device === "wasm") out.device = device;
  if (/^[1-8]$/.test(q.get("threads") ?? "")) out.threads = Number(q.get("threads"));
  const wasm = q.get("wasm");
  if (wasm === "plain" || wasm === "bundled") out.wasmBuild = wasm;
  return out;
}
