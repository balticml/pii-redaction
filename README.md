# pii-redaction

Blacks out the personal details in an e-mail, a contract or a form before anyone pastes it into
an AI tool: names, addresses, e-mail addresses, phone numbers, IBANs, payment cards, national ID
numbers and dates of birth, in English, Polish, German, French, Spanish and Lithuanian. It runs
in the browser: [balticml.eu/demos/pii-redaction](https://balticml.eu/demos/pii-redaction/).

- Model: [`jhu-clsp/mmBERT-small`](https://huggingface.co/jhu-clsp/mmBERT-small) (ModernBERT,
  hidden 384), its first 12 of 22 layers fine-tuned to tag the words of personal details.
- Rules: identifiers with a fixed shape, accepted only when their check digits hold (IBAN mod 97,
  Luhn, PESEL, Lithuanian asmens kodas, German Steuer-ID, French NIR, Spanish DNI/NIE, UK
  National Insurance number), e-mail addresses and phone numbers. Model and rules are merged.
- Data: no real personal data anywhere. A local LLM wrote 2,074 messages with placeholders where
  the details go; the placeholders are filled with made-up values, so every character has an
  exact label. 60 hand-written messages, 10 per language, are the test that matters.
- Baselines: the rules alone, and a local open LLM (Qwen 2.5 7B instruct, int4, through
  Ollama) asked to list the details.
- Runtime: ONNX, weight-only int8, transformers.js on WASM (WebGPU with `?device=webgpu`).
  36 MB plus a 1.6 MB tokenizer. Text never leaves the page.

## The problem

Teams paste customer e-mails, contracts and tickets into ChatGPT-style tools every day, and with
them names, account numbers and ID numbers that should not leave the company. A hosted LLM
cannot be the filter: the text would already have left. A small model that runs where the text
is written can be, if it misses almost nothing. Missing a detail is the costly error, so the
benchmark counts details caught first and bars on harmless words second.

## Results

<!-- RESULTS:BEGIN -->
**Hand-written messages (60, 172 details) and held-out texts (%)**

| run | model | caught | precise | exact F1 | held-out caught | held-out precise |
|---|---|---|---|---|---|---|
| rules alone | — | 39.0 | 100.0 | 56.1 | 36.3 | 100.0 |
| 20261106-163811-mmbert-small (shipped) | 12 layers, seed 42 | 98.3 | 94.4 | 93.2 | 99.9 | 99.6 |
| 20261106-164058-mmbert-small-seed7 | 12 layers, seed 7 | 98.3 | 94.9 | 93.7 | 99.9 | 99.5 |
| 20261106-164334-mmbert-small-seed2026 | 12 layers, seed 2026 | 98.8 | 95.5 | 93.7 | 99.8 | 99.3 |
| 20261106-164602-mmbert-small-l16 | 16 layers, seed 42 | 98.3 | 95.0 | 92.9 | 99.9 | 99.3 |
| 20261106-170948-baseline-qwen2.5 | qwen2.5:7b-instruct-q4_K_M, 498 ms median per text | 94.8 | 94.8 | 82.0 | 91.9 | 83.0 |

**Details caught per language and per kind, hand-written messages (%)**

| language | details | rules alone | model + rules | qwen2.5:7b-instruct-q4_K_M |
|---|---|---|---|---|
| en | 28 | 39.3 | 100.0 | 89.3 |
| pl | 29 | 34.5 | 100.0 | 100.0 |
| de | 30 | 33.3 | 93.3 | 93.3 |
| fr | 29 | 41.4 | 100.0 | 89.7 |
| es | 29 | 44.8 | 100.0 | 100.0 |
| lt | 27 | 40.7 | 96.3 | 96.3 |

| kind | details | rules alone | model + rules | qwen2.5:7b-instruct-q4_K_M |
|---|---|---|---|---|
| NAME | 73 | 0.0 | 97.3 | 87.7 |
| ADDRESS | 16 | 0.0 | 93.8 | 100.0 |
| BIRTHDATE | 16 | 0.0 | 100.0 | 100.0 |
| EMAIL | 16 | 100.0 | 100.0 | 100.0 |
| PHONE | 23 | 100.0 | 100.0 | 100.0 |
| IBAN | 13 | 100.0 | 100.0 | 100.0 |
| CARD | 7 | 100.0 | 100.0 | 100.0 |
| ID | 8 | 100.0 | 100.0 | 100.0 |

**Browser artifact**

| run | params | vocab | int8 | tokenizer | int8 = fp32 spans | caught | precise | ORT CPU |
|---|---|---|---|---|---|---|---|---|
| 20261106-163811-mmbert-small | 33.5M | 26,897 of 256,000 | 36.2 MB | 1.6 MB | 57 of 60 | 98.3 | 91.4 | 18 ms |
<!-- RESULTS:END -->

"Caught": a detail counts when every letter and digit of it is under a bar, whatever label the
bar carries (a name hidden as an address is still hidden). "Precise": the share of bars that
cover part of a detail. "Exact F1": bars with the detail's exact start, end and label. Model rows
are model and rules merged, as the widget runs them. The hand-written set is
`data/realistic/test.jsonl` (support e-mails, chat lines, call notes, rental contracts, forms,
replies from an agent, one message without any detail per language), its details marked inline
as `[[LABEL|text]]`. "Held-out" is 775 generated texts from carriers no model was trained on
(one carrier in ten, filled four times); the LLM row scores 50 of them per language. The
browser row is the exported int8 model with the pruned tokenizer, the files the widget loads;
"int8 = fp32 spans" counts the hand-written messages on which the int8 graph draws exactly the
bars the fp32 graph draws, both with the full tokenizer.

- The shipped run (`20261106-163811`, 12 layers) with the rules catches 169 of the 172 details
  in the hand-written messages, 98.3%; the same recipe with seeds 7 and 2026 catches 98.3 and
  98.8, and 16 layers 98.3, so the 12-layer model is kept. The three misses: a surname after
  "Herrn" in a payroll note ("Weber"), a German address barred only in part ("Am Mühlbach 3,
  79098 Freiburg im Breisgau"), and a first name typed in lower case in a chat line ("mantas").
- The rules alone catch 39.0%: every e-mail address, phone number, IBAN, card and ID number, and
  none of the 105 names, addresses and dates of birth.
- The open LLM (Qwen 2.5 7B instruct, int4, run `20261106-170948`) catches 94.8%, with as many
  of its bars on a detail (94.8%). It misses 9 details, all of them names, most of them the
  name a message is signed with ("Oliver Brennan", "Sabine Krüger", "Tomas Petrauskas"), and
  bars amounts, invoice numbers and times. It takes 498 ms per message (median) on the GPU; the
  tagger 18 ms on four CPU threads.
- In the browser (int8, pruned vocabulary and tokenizer) the tagger catches the same 98.3%,
  with 91.4% of its 186 bars on a detail instead of 94.4% of 180 for the trained model with the
  full vocabulary. The pruning costs that precision, not int8: on the pruned graph with the
  full tokenizer fp32 and int8 both catch 97.1% with 93.3% of their bars on a detail, and draw
  the same bars on 57 of the 60 messages. The stray bars are customer and order numbers taken
  for IDs or cards, company names taken for people ("Distribuciones Levante", "Bałtyk
  Logistic"), and a city or a weekday.
- The held-out generated texts are nearly solved (99.9 caught): their sentences come from the
  same LLM as the training carriers. They test the pipeline, not the model.

## Reproduce

Python 3.11 or 3.12, [uv](https://docs.astral.sh/uv/), an NVIDIA GPU for training (minutes on
an RTX 5070 Ti) and [Ollama](https://ollama.com) for the carriers and the LLM baseline.

```bash
uv sync
uv run pii-carriers                     # data/carriers/*.jsonl: about 3 hours with gpt-oss:20b (committed)
uv run pii-data                         # data/pii/{train,validation,test}.jsonl: 17,914 / 768 / 775 texts
uv run pii-train --config configs/mmbert-small.yaml    # about 3 minutes
uv run pii-eval --run runs/<dir>
uv run pii-baseline --model qwen2.5:7b-instruct-q4_K_M
uv run pii-export --run runs/<dir> --out artifacts/mmbert-small-pii-redaction
uv run pii-report --shipped runs/<dir> --artifact artifacts/mmbert-small-pii-redaction
```

The widget's own code on the export, checked against Python span by span:

```bash
npm install --prefix <dir> @huggingface/transformers@4.3.1    # any directory outside the repo
node scripts/js-parity.mjs artifacts/mmbert-small-pii-redaction <dir>
```

### Development

```bash
uv run ruff check . && uv run ruff format --check .   # lint and format
uv run mypy                                           # strict, src and tests
uv run pytest                                         # synthetic data, CPU, seconds
node --test "web/*.test.js"                           # widget, parity with Python
npx prettier@3.3.3 --check "web/*.js" "scripts/*.mjs"  # widget and script format
npx -p typescript@5.6.3 tsc -p jsconfig.json          # widget JSDoc types
```

CI runs all of them, Python on 3.11 and 3.12 from the lockfile.

## Design

- **Model and rules, each where it is strong.** A checksum knows that a 28-character string is
  an IBAN with more certainty than any model, and no pattern knows that "Kowalczyk" is a
  surname. Where both mark the same characters the merged bar covers both and keeps the rule's
  label. The rules exist twice, in Python and in JavaScript; the shared cases in
  `tests/rules_cases.json` and `tests/words_cases.json` keep the two equal.
- **Carriers, not a PII dataset.** The public PII datasets are generated too, and the largest
  (ai4privacy 400k) allows no commercial use without an agreement. Here a local LLM writes the
  text around the details and never a detail itself: a carrier in which the rules or the
  first-name lists find something the LLM wrote out is rejected and asked for again, because an
  unmarked name in training text teaches the tagger that names are not personal. Filling each
  carrier twelve times with new made-up people gives exact labels for free. All 2,074 carriers
  share one LLM's habits, and so do the held-out texts.
- **Words, not tokens.** The tagger labels words (a run of letters and digits or one other
  character), each tokenized with the whitespace before it. transformers.js gives no offset
  mapping; this way every token belongs to one known word and the browser knows where each bar
  goes. BPE then never merges across a word boundary, so the model sees a slightly different
  tokenization than in pre-training; it trains on exactly the one it sees in use.
- **A pruned vocabulary.** The export keeps the 26,897 embedding rows the training text uses
  and maps every other id to UNK inside the graph; the tokenizer is pruned to match, so a word
  the training text never used splits into smaller known pieces. 36 MB instead of about 120.
  Keeping the first 32,768 ids as well (45 MB) caught the same share of details.
- **Recall over precision.** Every merge widens a bar rather than splitting it, and a word only
  partly inside a detail counts as inside. A bar over a customer number costs a re-read; a
  missed IBAN costs a leak.

## How it works

| module | job |
|---|---|
| `checksums.py` | check digits of every identifier the rules accept, and generators that respect them |
| `rules.py` | the rule layer and the merge with the model's spans (`web/rules.js` is the same) |
| `values.py` | made-up names, addresses, phones, IBANs, cards, IDs and birth dates per language |
| `carriers.py` | messages with placeholders, written by a local LLM, checked, resumable |
| `data.py` | carriers filled and split by carrier; the hand-written messages parsed |
| `words.py`, `tagging.py` | words, windows of 256 tokens, BIO tags and their decoding (`web/words.js`, `web/tagging.js`) |
| `train.py`, `predict.py` | the fine-tune; whole texts through PyTorch or ONNX Runtime |
| `metrics.py`, `evaluate.py` | details caught, bars on a detail, exact F1, every error saved |
| `baseline.py` | the local LLM asked for a JSON list of details, scored the same way |
| `export.py`, `quantize.py`, `tokenizer_prune.py` | pruned vocabulary, ONNX, int8, small tokenizer, parity |
| `report.py` | the tables above, from `runs/` and `artifacts/` |
| `web/redact-widget.js` | the widget: example texts, black bars left to right, placeholders, copy |
| `web/redact-widget.css` | the widget's styles, on the page's colour and font tokens |

## Limitations

- The 60 hand-written messages were written by the same person who wrote the prompts for the
  carriers, with different texts, names and numbers; the result is an upper bound, and on 172
  details one miss is 0.6 points.
- The phone rule was shaped on the hand-written set, where it must not mark hyphenated order
  numbers, so the rules' precision there is optimistic. The tagger was not tuned on that set.
- Six languages. mmBERT reads many more and the rules cover identifiers of more countries, but
  names and addresses in other languages are untested.
- Not tagged: company names, customer and order numbers, licence plates, health details, ages.
  Customer numbers are sometimes barred as IDs.
- Polish and Lithuanian names change their ending with their role in the sentence; the carriers
  hold names in their basic form, so inflected names rest on what mmBERT already knew. The
  hand-written set has some ("Martą Lewandowską", "Teresy Grabowskiej") and they were caught.
- The widget reads text as it is pasted. Text in decomposed Unicode (NFD, a letter and its
  accent as two characters) or with a stray byte order mark is split into words differently
  from the training text, so names with accents can be missed there.

## Licence

Code: Apache-2.0. Model: Apache-2.0, fine-tuned from mmBERT-small (MIT). Carriers: written by
gpt-oss-20b (Apache-2.0) for this repo. Names: Faker's lists (MIT) and the lists in
`values.py`. E-mail domains are the ones reserved for examples (RFC 2606).
