"""Shared fixtures: tiny filled texts (the schema of data.py) and a tiny random tagger.

No network, no GPU: every test runs on a CPU runner in seconds.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

TEXTS = [
    ("Anna Nowak , tel . 604 118 273", [[0, 10, "NAME"], [18, 29, "PHONE"]]),
    ("order 48213 is late", []),
    ("write to Jan at jan @ example . com", [[9, 12, "NAME"], [16, 34, "EMAIL"]]),
]


@pytest.fixture(scope="session")
def data_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("pii")
    rows = [
        {"id": f"en-{i:04d}-0", "lang": "en", "text": t, "spans": s}
        for i, (t, s) in enumerate(TEXTS)
    ]
    for split in ("train", "validation", "test"):
        lines = "".join(json.dumps(r) + "\n" for r in rows)
        (out / f"{split}.jsonl").write_text(lines, encoding="utf-8")
    return out


@pytest.fixture(scope="session")
def tiny_model_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A randomly initialised 2-layer ModernBERT encoder with a word-level vocabulary."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import ModernBertConfig, ModernBertModel, PreTrainedTokenizerFast

    out = tmp_path_factory.mktemp("tiny-model")
    words = [w for t, _ in TEXTS for w in t.split()]
    vocab = [*dict.fromkeys(["<unk>", "<bos>", "<eos>", "<pad>", "<mask>", *words])]
    tok = Tokenizer(models.WordLevel({w: i for i, w in enumerate(vocab)}, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        unk_token="<unk>",
        bos_token="<bos>",
        eos_token="<eos>",
        pad_token="<pad>",
        mask_token="<mask>",
        model_max_length=64,
    )
    cfg = ModernBertConfig(
        vocab_size=len(vocab),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        max_position_embeddings=64,
        global_attn_every_n_layers=1,
        local_attention=8,
        pad_token_id=fast.pad_token_id,
        bos_token_id=fast.bos_token_id,
        eos_token_id=fast.eos_token_id,
        cls_token_id=fast.bos_token_id,
        sep_token_id=fast.eos_token_id,
    )
    ModernBertModel(cfg).save_pretrained(str(out))
    fast.save_pretrained(str(out))
    return out
