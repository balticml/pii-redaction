from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from pii_redaction import tokenizer_prune as tp

CORPUS = [
    "where is my order",
    "please cancel my order",
    "i want my money back",
    "gdzie jest moje zamówienie",
    "ich möchte meine bestellung stornieren",
    "my parcel never arrived",
    "the invoice for order number",
] * 20


@pytest.fixture(scope="module")
def bpe() -> Tokenizer:
    tok = Tokenizer(models.BPE(unk_token="<unk>", byte_fallback=True))
    tok.pre_tokenizer = pre_tokenizers.Metaspace()
    tok.decoder = decoders.Metaspace()
    bytes_ = [f"<0x{i:02X}>" for i in range(256)]
    trainer = trainers.BpeTrainer(vocab_size=400, special_tokens=["<unk>", *bytes_])
    tok.train_from_iterator(CORPUS, trainer)
    return tok


def test_a_derivation_starts_from_characters_and_ends_in_the_token(bpe: Tokenizer) -> None:
    model = json.loads(bpe.to_str())["model"]
    ranks = {(m[0], m[1]): r for r, m in enumerate(model["merges"])}
    for token in ["▁order", "▁my", "▁cancel"]:
        steps = tp.derivation(token, ranks)
        assert steps[-1] == token
        assert set(token) <= set(steps)


def test_the_pruned_tokenizer_keeps_ids_and_splits_kept_text_identically(bpe: Tokenizer) -> None:
    full = json.loads(bpe.to_str())
    keep = set(bpe.encode("where is my order please cancel").ids)
    pruned_json, stats = tp.prune(full, keep)
    assert stats["vocab"][1] < stats["vocab"][0]
    assert stats["merges"][1] < stats["merges"][0]
    assert stats["kept_by_export"] == len(keep)
    assert all(full["model"]["vocab"][t] == i for t, i in pruned_json["model"]["vocab"].items())
    pruned = Tokenizer.from_str(json.dumps(pruned_json))
    for text in ["where is my order", "please cancel my order", "my order is where"]:
        assert set(bpe.encode(text).ids) <= keep
        assert pruned.encode(text).ids == bpe.encode(text).ids
    # a word outside the kept tokens comes out in smaller pieces instead
    assert pruned.encode("invoice").ids != bpe.encode("invoice").ids


def test_kept_ids_are_read_off_the_vocabulary_map_of_the_graph(tmp_path: Path) -> None:
    unk, vocab_size = 0, 12
    vocab_map = np.zeros(vocab_size, dtype=np.int64)  # every id to UNK's row, except three
    vocab_map[[3, 7, 8]] = [1, 2, 3]
    graph = helper.make_graph(
        [helper.make_node("Gather", ["vocab_map", "ids"], ["rows"])],
        "g",
        [helper.make_tensor_value_info("ids", TensorProto.INT64, [None])],
        [helper.make_tensor_value_info("rows", TensorProto.INT64, [None])],
        [numpy_helper.from_array(vocab_map, "vocab_map")],
    )
    path = tmp_path / "m.onnx"
    onnx.save(helper.make_model(graph), str(path))
    assert tp.kept_ids(path, vocab_size, unk) == {unk, 3, 7, 8}
    with pytest.raises(ValueError, match="expected one vocabulary map"):
        tp.kept_ids(path, vocab_size + 1, unk)
