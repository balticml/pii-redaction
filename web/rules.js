/* The rule layer: identifiers with a fixed shape, accepted only when their check digits hold.
   The same patterns and checks as src/pii_redaction/rules.py and checksums.py;
   tests/rules_cases.json is run by both test suites. */

/** @typedef {{ start: number, end: number, label: string }} Span */

export const LABELS = ["NAME", "ADDRESS", "BIRTHDATE", "EMAIL", "PHONE", "IBAN", "CARD", "ID"];

/** @type {Record<string, number>} full IBAN length per country */
export const IBAN_LENGTH = {
  AT: 20, BE: 16, BG: 22, CH: 21, CY: 28, CZ: 24, DE: 22, DK: 18, EE: 20, ES: 24, FI: 18, FR: 27,
  GB: 22, GR: 27, HR: 21, HU: 28, IE: 22, IT: 27, LT: 20, LU: 20, LV: 21, MT: 31, NL: 18, NO: 15,
  PL: 28, PT: 25, RO: 24, SE: 24, SI: 19, SK: 24,
}; // prettier-ignore

const NOT_AFTER = String.raw`(?<![\p{L}\p{N}])`;
const NOT_BEFORE = String.raw`(?![\p{L}\p{N}])`;
const re = (/** @type {string} */ source) => new RegExp(source, "gu");

const EMAIL = re(String.raw`[A-Za-z0-9._%+\-]+@[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)*\.[A-Za-z]{2,}`);
const IBAN = re(NOT_AFTER + String.raw`[A-Za-z]{2}[0-9]{2}(?: ?[A-Za-z0-9]){11,30}`); // any case
const CARD = re(String.raw`(?<![0-9])[0-9](?:[ \-]?[0-9]){12,22}(?![0-9])`);
const ELEVEN_DIGITS = re(NOT_AFTER + String.raw`(?:[0-9]{11}|[0-9]{2} [0-9]{3} [0-9]{3} [0-9]{3})` + NOT_BEFORE);
const FR_NIR = re(
  NOT_AFTER + String.raw`[12] ?[0-9]{2} ?[0-9]{2} ?(?:[0-9]{2}|2A|2B) ?[0-9]{3} ?[0-9]{3} ?[0-9]{2}` + NOT_BEFORE,
);
const ES_DNI = re(NOT_AFTER + String.raw`(?:[0-9]{8}|[XYZ]-?[0-9]{7})-?[A-Z]` + NOT_BEFORE);
const UK_NINO = re(NOT_AFTER + String.raw`[A-Z]{2} ?[0-9]{2} ?[0-9]{2} ?[0-9]{2} ?[A-D]` + NOT_BEFORE);
const PHONE = re(String.raw`(?<![\p{L}\p{N}+])(?:\+|\()?[0-9][0-9 ()./\-]{7,22}[0-9]` + NOT_BEFORE);
const AREA_CODE = /^(?:\+[0-9]{1,3} ?)?\(0?[0-9]{1,4}\) ?[0-9 /-]+$/;
const DOTTED = /^0[0-9](?:\.[0-9]{2}){4}$/;
const SPACED = /^[0-9]{1,5}(?: [0-9]{1,5}){2,}$/;
const ALNUM = /[\p{L}\p{N}]/u;

const compact = (/** @type {string} */ s) => s.replace(/[ -]/g, "");
const digitsOf = (/** @type {string} */ s) => s.replace(/[^0-9]/g, "");

/**
 * @param {string} digits
 * @returns {number}
 */
function mod97(digits) {
  let rest = 0;
  for (let i = 0; i < digits.length; i += 7) rest = Number(String(rest) + digits.slice(i, i + 7)) % 97;
  return rest;
}

/**
 * @param {string} iban without spaces
 * @returns {boolean}
 */
export function ibanValid(iban) {
  if (iban.length < 5 || !/^[A-Z]{2}[0-9]{2}[A-Z0-9]+$/.test(iban) || IBAN_LENGTH[iban.slice(0, 2)] !== iban.length) {
    return false;
  }
  const moved = iban.slice(4) + iban.slice(0, 4);
  return mod97([...moved].map((c) => parseInt(c, 36)).join("")) === 1;
}

/**
 * @param {string} digits
 * @returns {boolean}
 */
export function luhnValid(digits) {
  let total = 0;
  [...digits].reverse().forEach((c, i) => {
    const d = Number(c) * (i % 2 ? 2 : 1);
    total += d > 9 ? d - 9 : d;
  });
  return total % 10 === 0;
}

/**
 * @param {string} digits
 * @returns {boolean}
 */
export const cardValid = (digits) =>
  digits.length >= 13 && digits.length <= 19 && "23456".includes(digits[0]) && luhnValid(digits);

/**
 * @param {number} y
 * @param {number} m
 * @param {number} d
 * @returns {boolean}
 */
function isDate(y, m, d) {
  const t = new Date(Date.UTC(y, m - 1, d));
  return m >= 1 && m <= 12 && t.getUTCFullYear() === y && t.getUTCMonth() === m - 1 && t.getUTCDate() === d;
}

const PESEL_WEIGHTS = [1, 3, 7, 9, 1, 3, 7, 9, 1, 3];
/** @type {[number, number][]} month offset -> century */
const PESEL_CENTURY = [
  [80, 1800],
  [0, 1900],
  [20, 2000],
  [40, 2100],
  [60, 2200],
];

/**
 * @param {string} d
 * @returns {boolean}
 */
export function peselValid(d) {
  if (!/^[0-9]{11}$/.test(d)) return false;
  const month = Number(d.slice(2, 4));
  const century = PESEL_CENTURY.find(([o]) => month - o > 0 && month - o <= 12);
  if (!century || !isDate(century[1] + Number(d.slice(0, 2)), month - century[0], Number(d.slice(4, 6)))) {
    return false;
  }
  const total = PESEL_WEIGHTS.reduce((s, w, i) => s + w * Number(d[i]), 0);
  return (10 - (total % 10)) % 10 === Number(d[10]);
}

/**
 * @param {string} d
 * @returns {number}
 */
function ltCheck(d) {
  for (const weights of [
    [1, 2, 3, 4, 5, 6, 7, 8, 9, 1],
    [3, 4, 5, 6, 7, 8, 9, 1, 2, 3],
  ]) {
    const rest = weights.reduce((s, w, i) => s + w * Number(d[i]), 0) % 11;
    if (rest !== 10) return rest;
  }
  return 0;
}

/**
 * @param {string} d
 * @returns {boolean}
 */
export function ltCodeValid(d) {
  if (!/^[1-6][0-9]{10}$/.test(d)) return false;
  const century = 1800 + 100 * Math.floor((Number(d[0]) - 1) / 2);
  if (!isDate(century + Number(d.slice(1, 3)), Number(d.slice(3, 5)), Number(d.slice(5, 7)))) return false;
  return ltCheck(d) === Number(d[10]);
}

/**
 * @param {string} d
 * @returns {number}
 */
function iso7064(d) {
  let product = 10;
  for (const c of d) {
    const total = (Number(c) + product) % 10 || 10;
    product = (total * 2) % 11;
  }
  return (11 - product) % 10;
}

/**
 * German Steuer-ID: in the first ten digits one appears twice or three times, the rest once.
 * @param {string} d
 * @returns {boolean}
 */
export function deTaxIdValid(d) {
  if (!/^[1-9][0-9]{10}$/.test(d)) return false;
  /** @type {Record<string, number>} */
  const counts = {};
  for (const c of d.slice(0, 10)) counts[c] = (counts[c] ?? 0) + 1;
  const sorted = Object.values(counts).sort((a, b) => b - a);
  if (![2, 3].includes(sorted[0]) || sorted.slice(1).some((n) => n !== 1)) return false;
  return iso7064(d.slice(0, 10)) === Number(d[10]);
}

/**
 * French NIR; Corsica's 2A and 2B count as 19 and 18 for the key.
 * @param {string} s
 * @returns {boolean}
 */
export function frNirValid(s) {
  if (s.length !== 15 || !"12".includes(s[0]) || !/^[0-9]{2}$/.test(s.slice(13))) return false;
  const body = s.slice(0, 13).replace("2A", "19").replace("2B", "18");
  const month = Number(s.slice(3, 5));
  if (!/^[0-9]{13}$/.test(body) || month < 1 || month > 12) return false;
  return 97 - Number(BigInt(body) % 97n) === Number(s.slice(13));
}

const DNI_LETTERS = "TRWAGMYFPDXBNJZSQVHLCKE";

/**
 * Spanish DNI or NIE.
 * @param {string} s
 * @returns {boolean}
 */
export function esDniValid(s) {
  if (s.length !== 9) return false;
  let number = s.slice(0, 8);
  if ("XYZ".includes(number[0])) number = String("XYZ".indexOf(number[0])) + number.slice(1);
  return /^[0-9]{8}$/.test(number) && DNI_LETTERS[Number(number) % 23] === s[8];
}

const NINO_FIRST = "ABCEGHJKLMNOPRSTWXYZ";
const NINO_SECOND = "ABCEGHJKLMNPRSTWXYZ";
const NINO_NOT_ISSUED = ["BG", "GB", "KN", "NK", "NT", "TN", "ZZ"];

/**
 * @param {string} s
 * @returns {boolean}
 */
export const ukNinoValid = (s) =>
  s.length === 9 &&
  NINO_FIRST.includes(s[0]) &&
  NINO_SECOND.includes(s[1]) &&
  !NINO_NOT_ISSUED.includes(s.slice(0, 2)) &&
  /^[0-9]{6}$/.test(s.slice(2, 8)) &&
  "ABCD".includes(s[8]);

/**
 * 9 to 15 digits in a phone number's shape (see rules.phone_valid).
 * @param {string} c
 * @returns {boolean}
 */
export function phoneValid(c) {
  const digits = digitsOf(c).length;
  if (digits < 9 || digits > 15) return false;
  if (c.includes("(") || c.includes(")")) return AREA_CODE.test(c);
  if (c.includes(".")) return DOTTED.test(c);
  if (c.startsWith("+") || c.startsWith("0")) return true;
  return SPACED.test(c);
}

/**
 * @param {RegExp} pattern
 * @param {string} text
 * @returns {RegExpMatchArray[]}
 */
const matches = (pattern, text) => [...text.matchAll(pattern)];

/**
 * @param {string} text
 * @returns {Span[]}
 */
function ibans(text) {
  const out = [];
  for (const m of matches(IBAN, text)) {
    const start = m.index ?? 0;
    const length = IBAN_LENGTH[m[0].slice(0, 2).toUpperCase()];
    if (!length) continue;
    let seen = 0;
    let end = -1;
    for (let i = 0; i < m[0].length; i++) {
      if (m[0][i] !== " ") seen++;
      if (seen === length) {
        end = start + i + 1;
        break;
      }
    }
    if (end < 0) continue;
    if (!ALNUM.test(text.slice(end, end + 1)) && ibanValid(compact(text.slice(start, end)).toUpperCase())) {
      out.push({ start, end, label: "IBAN" });
    }
  }
  return out;
}

/**
 * @param {string} text
 * @returns {Span[]}
 */
function cards(text) {
  const out = [];
  for (const m of matches(CARD, text)) {
    const start = m.index ?? 0;
    const groups = [...m[0].matchAll(/[0-9]+/g)];
    for (let n = groups.length; n > 0; n--) {
      const g = groups[n - 1];
      const end = start + (g.index ?? 0) + g[0].length;
      if (cardValid(compact(text.slice(start, end)))) {
        out.push({ start, end, label: "CARD" });
        break;
      }
    }
  }
  return out;
}

/** @type {[RegExp, (s: string) => boolean][]} */
const ID_CHECKS = [
  [ELEVEN_DIGITS, (d) => peselValid(d) || ltCodeValid(d) || deTaxIdValid(d)],
  [FR_NIR, frNirValid],
  [ES_DNI, esDniValid],
  [UK_NINO, ukNinoValid],
];

/** @type {((text: string) => Span[])[]} in order of precedence */
const FINDERS = [
  (text) => matches(EMAIL, text).map((m) => span(m, "EMAIL")),
  ibans,
  cards,
  (text) =>
    ID_CHECKS.flatMap(([pattern, valid]) =>
      matches(pattern, text)
        .filter((m) => valid(compact(m[0])))
        .map((m) => span(m, "ID")),
    ),
  (text) =>
    matches(PHONE, text)
      .filter((m) => phoneValid(m[0]))
      .map((m) => span(m, "PHONE")),
];

/**
 * @param {RegExpMatchArray} m
 * @param {string} label
 * @returns {Span}
 */
const span = (m, label) => ({ start: m.index ?? 0, end: (m.index ?? 0) + m[0].length, label });

/**
 * @param {Span} a
 * @param {Span} b
 * @returns {number}
 */
const bySpan = (a, b) => a.start - b.start || a.end - b.end || (a.label < b.label ? -1 : a.label > b.label ? 1 : 0);

/**
 * Every identifier the rules accept in `text`, left to right, without overlaps.
 * @param {string} text
 * @returns {Span[]}
 */
export function findRules(text) {
  /** @type {Span[]} */
  const taken = [];
  for (const finder of FINDERS) {
    for (const s of finder(text)) {
      if (!taken.some((t) => s.start < t.end && t.start < s.end)) taken.push(s);
    }
  }
  return taken.sort(bySpan);
}

/**
 * The model's spans and the rules' in one list; overlapping spans become one, with the rule's
 * label when a rule is part of it (see rules.merge).
 * @param {Span[]} model
 * @param {Span[]} rules
 * @returns {(Span & { rule: boolean })[]}
 */
export function mergeSpans(model, rules) {
  const ranked = [...rules.map((s) => ({ s, rule: 1 })), ...model.map((s) => ({ s, rule: 0 }))].sort(
    (a, b) => bySpan(a.s, b.s) || a.rule - b.rule,
  );
  /** @type {{ s: Span, rule: number }[]} */
  const out = [];
  for (const { s, rule } of ranked) {
    const last = out.at(-1);
    if (last && s.start < last.s.end) {
      const label = last.rule >= rule ? last.s.label : s.label;
      out[out.length - 1] = {
        s: { start: last.s.start, end: Math.max(last.s.end, s.end), label },
        rule: Math.max(last.rule, rule),
      };
    } else {
      out.push({ s, rule });
    }
  }
  return out.map(({ s, rule }) => ({ ...s, rule: rule === 1 }));
}
