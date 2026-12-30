"""A smaller tokenizer.json for an export with a pruned vocabulary, token ids unchanged.

The full mmBERT tokenizer holds 256,000 tokens and 580,604 BPE merges; the browser builds them
into about 90 MB of objects. A pruned export only knows the tokens it kept (every other id is
mapped to UNK inside the graph, see export.py), so the tokenizer can drop what can never reach
the model as anything but UNK.

Kept: the export's tokens, every token BPE passes through on the way to one of them (its
derivation from single characters with the full merge list), the 256 byte-fallback tokens and
the special tokens; merges whose result is kept. Ids stay as they are, so the same ONNX graph
serves both tokenizers.

Exact for every text whose full tokenization uses only kept tokens: at each step full BPE
applies the lowest-ranked merge among adjacent pairs; on such a text every merge it applies
builds a kept token (a final one or an intermediate on the way to one), so the pruned list
holds it, and as the pruned list is a subset, it is also the lowest-ranked one there. By
induction both produce the same pieces. A word with a token outside the export (the model
sees UNK there) is split into smaller known pieces instead; `export.py` measures what that
costs on the hand-written messages.
"""

from __future__ import annotations

import copy
import itertools
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

from pii_redaction.files import JsonDict

Merge = tuple[str, str]


def kept_ids(onnx_path: Path, vocab_size: int, unk_id: int) -> set[int]:
    """Ids the graph does not send to UNK, read off its vocabulary map initializer."""
    graph = onnx.load(str(onnx_path), load_external_data=False).graph
    maps = [
        numpy_helper.to_array(t)
        for t in graph.initializer
        if t.data_type == onnx.TensorProto.INT64 and list(t.dims) == [vocab_size]
    ]
    if len(maps) != 1:
        raise ValueError(f"expected one vocabulary map of length {vocab_size}, found {len(maps)}")
    vocab_map = maps[0]
    return {int(i) for i in np.flatnonzero(vocab_map != vocab_map[unk_id])} | {unk_id}


def derivation(token: str, ranks: dict[Merge, int]) -> list[str]:
    """Every token BPE forms while building `token` from its characters (the result last)."""
    parts = list(token)
    seen = list(parts)
    while len(parts) > 1:
        pairs = [(ranks.get(pair), i) for i, pair in enumerate(itertools.pairwise(parts))]
        pairs = [(r, i) for r, i in pairs if r is not None]
        if not pairs:
            break
        _, i = min(pairs)
        parts[i : i + 2] = [parts[i] + parts[i + 1]]
        seen.append(parts[i])
    return seen


def _as_pair(merge: str | list[str]) -> Merge:
    """A merge as tokenizer.json stores it, `"a b"` (older format) or `["a", "b"]`."""
    a, b = merge.split(" ", 1) if isinstance(merge, str) else merge
    return a, b


def prune(tokenizer: JsonDict, keep: set[int]) -> tuple[JsonDict, JsonDict]:
    """The tokenizer.json content without what cannot lead to a kept id, and the counts."""
    model = tokenizer["model"]
    vocab: dict[str, int] = model["vocab"]
    merges = [_as_pair(m) for m in model["merges"]]
    ranks = {pair: r for r, pair in enumerate(merges)}
    by_id = {i: t for t, i in vocab.items()}
    needed: set[str] = set()
    for i in keep:
        token = by_id.get(i)
        if token is not None:
            needed.add(token)
            needed.update(derivation(token, ranks))
    needed.update(t for t in vocab if t.startswith("<0x") and t.endswith(">") and len(t) == 6)
    needed.update(a["content"] for a in tokenizer.get("added_tokens", []) if a["content"] in vocab)
    if model.get("unk_token"):
        needed.add(model["unk_token"])
    new_vocab = {t: i for t, i in vocab.items() if t in needed}
    new_merges = [m for m in merges if m[0] in needed and m[1] in needed and m[0] + m[1] in needed]
    out = copy.deepcopy(tokenizer)
    out["model"]["vocab"] = new_vocab
    plain = isinstance(model["merges"][0], str)
    out["model"]["merges"] = [" ".join(m) if plain else list(m) for m in new_merges]
    stats: JsonDict = {
        "vocab": [len(vocab), len(new_vocab)],
        "merges": [len(merges), len(new_merges)],
        "kept_by_export": len(keep),
    }
    return out, stats
