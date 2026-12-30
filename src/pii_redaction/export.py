"""Export a run for transformers.js: pruned vocabulary, ONNX, weight-only int8, small tokenizer.

    pii-export --run runs/<dir> --out artifacts/mmbert-small-pii-redaction

The embedding rows of the tokens seen in the training and validation texts are kept (plus the
special tokens, and the first n ids with `--keep-first n`) and ids are remapped inside the graph,
so token ids never change. Writes the transformers.js layout: `<out>/config.json`, tokenizer
files, `<out>/onnx/model.onnx` and `<out>/onnx/model_quantized.onnx`, and `<out>/export.json`
with sizes, the agreement of each ONNX file with PyTorch, the score with the full and the pruned
tokenizer, and the CPU latency, plus `<out>/parity.json`: the spans the int8 model finds in the
hand-written messages, which `scripts/js-parity.mjs` checks the widget against. CPU only.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch
from tokenizers import Tokenizer
from torch import nn
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from pii_redaction import data, evaluate, rules, words
from pii_redaction.cli import parser, prepare_console
from pii_redaction.files import JsonDict, read_json, write_json
from pii_redaction.latency import median_ms
from pii_redaction.predict import Forward, tag_texts
from pii_redaction.quantize import quantize_weight_only_int8
from pii_redaction.tokenizer_prune import kept_ids, prune

OPSET = 17
TOKENIZER_FILES = (
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
)


class ExportWrapper(nn.Module):
    """(input_ids, attention_mask) -> logits, with the ids remapped to the pruned vocabulary."""

    vocab_map: torch.Tensor

    def __init__(self, model: PreTrainedModel, vocab_map: torch.Tensor):
        super().__init__()
        self.model = model
        self.register_buffer("vocab_map", vocab_map)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        ids = self.vocab_map[input_ids]
        logits: torch.Tensor = self.model(input_ids=ids, attention_mask=attention_mask).logits
        return logits


class HfTokenizer:
    """A `tokenizers.Tokenizer` with the batch call `words.encode` expects."""

    def __init__(self, tok: Tokenizer):
        self.tok = tok

    def __call__(self, text: list[str], *, add_special_tokens: bool) -> dict[str, list[list[int]]]:
        encs = self.tok.encode_batch(text, add_special_tokens=add_special_tokens)
        return {"input_ids": [e.ids for e in encs]}


def used_ids(tokenizer: PreTrainedTokenizerBase) -> set[int]:
    """Every id the word pieces of the training and validation texts produce."""
    ids: set[int] = set()
    for split in ("train", "validation"):
        for row in data.read_split(split):
            ids.update(i for piece in words.encode(tokenizer, row["text"])[1] for i in piece)
    return ids


def prune_vocabulary(
    model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase, keep_first: int
) -> torch.Tensor:
    """Keep the rows of `used_ids`, the specials and the first `keep_first` ids of the vocabulary.

    BPE adds tokens in order of frequency, so the first ids are the common pieces of every
    language the tokenizer saw: names the training texts never used still split into pieces
    the model knows. Returns the old -> new id map.
    """
    keep = used_ids(tokenizer) | {i for i in tokenizer.all_special_ids if i is not None}
    keep |= set(range(min(keep_first, model.config.vocab_size)))
    unk = tokenizer.unk_token_id
    kept = sorted(keep | {unk})
    new_of_old = {old: new for new, old in enumerate(kept)}
    vocab_map = torch.full((model.config.vocab_size,), new_of_old[unk], dtype=torch.long)
    for old, new in new_of_old.items():
        vocab_map[old] = new
    old_embeddings = model.get_input_embeddings()
    assert isinstance(old_embeddings, nn.Embedding)
    new_embeddings = nn.Embedding(len(kept), old_embeddings.embedding_dim)
    new_embeddings.weight.data = old_embeddings.weight.data[torch.tensor(kept)].clone()
    model.set_input_embeddings(new_embeddings)
    return vocab_map


def export_onnx(wrapper: ExportWrapper, tokenizer: PreTrainedTokenizerBase, path: Path) -> None:
    sample = tokenizer(
        ["Anna Nowak, ul. Długa 5", "call me on +44 7700 900123"], padding=True, return_tensors="pt"
    )
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (sample["input_ids"], sample["attention_mask"]),
            str(path),
            input_names=["input_ids", "attention_mask"],
            output_names=["logits"],
            dynamic_axes={
                "input_ids": {0: "batch", 1: "sequence"},
                "attention_mask": {0: "batch", 1: "sequence"},
                "logits": {0: "batch", 1: "sequence"},
            },
            opset_version=OPSET,
            dynamo=False,
            do_constant_folding=True,
        )
    onnx.checker.check_model(str(path))


def ort_forward(path: Path, threads: int = 4) -> Forward:
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])

    def forward(ids: np.ndarray, mask: np.ndarray) -> np.ndarray:
        logits: np.ndarray = session.run(["logits"], {"input_ids": ids, "attention_mask": mask})[0]
        return logits

    return forward


def torch_forward(wrapper: ExportWrapper) -> Forward:
    @torch.no_grad()
    def forward(ids: np.ndarray, mask: np.ndarray) -> np.ndarray:
        logits: np.ndarray = wrapper(torch.from_numpy(ids), torch.from_numpy(mask)).numpy()
        return logits

    return forward


def merged_score(rows: list[data.Row], spans: list[list[rules.Span]]) -> dict[str, Any]:
    merged = [rules.merge(s, rules.find(r["text"])) for r, s in zip(rows, spans, strict=True)]
    score: dict[str, Any] = evaluate.report(rows, merged)["all"]
    return score


def export(run_dir: Path, out_dir: Path, keep_first: int = 0) -> JsonDict:
    model_dir = run_dir / "model"
    model = AutoModelForTokenClassification.from_pretrained(
        model_dir, attn_implementation="eager", reference_compile=False, torch_dtype=torch.float32
    ).eval()
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    summary = read_json(run_dir / "summary.json")
    vocab_size = int(model.config.vocab_size)
    vocab_map = prune_vocabulary(model, tokenizer, keep_first)
    wrapper = ExportWrapper(model, vocab_map).eval()
    stats: JsonDict = {
        "run": run_dir.name,
        "params": sum(p.numel() for p in model.parameters()),
        "vocab": [vocab_size, int(model.get_input_embeddings().num_embeddings)],
        "keep_first": keep_first,
    }

    onnx_dir = out_dir / "onnx"
    onnx_dir.mkdir(parents=True, exist_ok=True)
    for name in TOKENIZER_FILES:
        if (model_dir / name).exists():
            shutil.copy(model_dir / name, out_dir / name)
    cfg = read_json(out_dir / "config.json")
    cfg["vocab_size"] = vocab_size  # the tokenizer's ids; the graph maps them to the kept rows
    cfg["max_length"], cfg["overlap"] = summary["max_length"], summary["overlap"]
    write_json(out_dir / "config.json", cfg)

    files = {
        "model.onnx": onnx_dir / "model.onnx",
        "model_quantized.onnx": onnx_dir / "model_quantized.onnx",
    }
    export_onnx(wrapper, tokenizer, files["model.onnx"])
    stats["quantized"] = quantize_weight_only_int8(
        files["model.onnx"], files["model_quantized.onnx"]
    )
    stats["size_mb"] = {k: round(v.stat().st_size / 1e6, 1) for k, v in files.items()}

    rows = data.load_realistic()
    texts = [r["text"] for r in rows]
    special = (tokenizer.bos_token_id, tokenizer.eos_token_id, tokenizer.pad_token_id)
    options = {
        "special": special,
        "max_length": summary["max_length"],
        "overlap": summary["overlap"],
    }
    reference = tag_texts(texts, tokenizer, torch_forward(wrapper), **options)
    stats["parity"] = {"n": len(texts), "torch": merged_score(rows, reference)}
    for name, path in files.items():
        got = tag_texts(texts, tokenizer, ort_forward(path), **options)
        same = sum(a == b for a, b in zip(got, reference, strict=True))
        stats["parity"][name] = {"same_spans": same, "score": merged_score(rows, got)}

    stats["tokenizer"] = prune_tokenizer(out_dir)
    pruned = HfTokenizer(Tokenizer.from_file(str(out_dir / "tokenizer.json")))
    int8 = ort_forward(files["model_quantized.onnx"])
    got = tag_texts(texts, pruned, int8, **options)
    stats["tokenizer"]["score_pruned"] = merged_score(rows, got)
    # What the browser must reproduce: scripts/js-parity.mjs runs the widget's code on these.
    parity = [{"text": t, "spans": [list(s) for s in g]} for t, g in zip(texts, got, strict=True)]
    write_json(out_dir / "parity.json", parity)

    stats["latency_ms_cpu_4_threads"] = (
        median_ms(lambda: [tag_texts([t], pruned, int8, **options) for t in texts[:20]]) / 20
    )
    write_json(out_dir / "export.json", stats)
    return stats


def prune_tokenizer(out_dir: Path) -> JsonDict:
    """Replace `tokenizer.json` by the pruned one; the original stays as `tokenizer.full.json`."""
    path, backup = out_dir / "tokenizer.json", out_dir / "tokenizer.full.json"
    shutil.copyfile(path, backup)
    full = json.loads(backup.read_text(encoding="utf-8"))
    vocab = full["model"]["vocab"]
    keep = kept_ids(out_dir / "onnx" / "model_quantized.onnx", len(vocab), vocab["<unk>"])
    pruned, stats = prune(full, keep)
    path.write_text(
        json.dumps(pruned, ensure_ascii=False, separators=(",", ":")), "utf-8", newline="\n"
    )
    stats["bytes"] = [backup.stat().st_size, path.stat().st_size]
    return stats


def main(argv: list[str] | None = None) -> None:
    prepare_console()
    p = parser(__doc__)
    p.add_argument("--run", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--keep-first", type=int, default=0, help="also keep the first n token ids")
    a = p.parse_args(argv)
    stats = export(a.run, a.out, a.keep_first)
    print(
        json.dumps(
            {k: stats[k] for k in ("params", "vocab", "size_mb", "latency_ms_cpu_4_threads")}
        )
    )


if __name__ == "__main__":
    main()
