"""Fine-tune mmBERT-small to tag the words of personal details.

    pii-train --config configs/mmbert-small.yaml
    pii-train --config configs/smoke.yaml

Writes `runs/<timestamp>-<name>/` with `config.yaml`, `log_history.json`, `summary.json` and the
model in `model/`. The run directory is the single source of truth for a result.
"""

from __future__ import annotations

import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import yaml
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    DataCollatorForTokenClassification,
    EvalPrediction,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    Trainer,
    TrainingArguments,
)

from pii_redaction import data, words
from pii_redaction.cli import parser, prepare_console
from pii_redaction.config import load_config
from pii_redaction.files import new_run_dir, write_json
from pii_redaction.tagging import IGNORE, TAG_ID, TAGS, features, word_tags


@dataclass
class TrainConfig:
    """The settings of a training run, read from a file in `configs/`."""

    name: str = "mmbert-small"
    model: str = "jhu-clsp/mmBERT-small"
    layers: int | None = None  # keep only the first n encoder layers
    max_length: int = 256
    overlap: int = 16  # words shared by consecutive windows of a long text
    epochs: float = 3.0
    learning_rate: float = 5e-5
    batch_size: int = 32
    eval_batch_size: int = 64
    warmup_ratio: float = 0.06
    weight_decay: float = 0.01
    dropout: float = 0.0
    limit: int | None = None  # first n training texts (smoke runs)
    bf16: bool = True
    seed: int = 42
    logging_steps: int = 50
    data_dir: str = "data/pii"
    runs_dir: str = "runs"


def encode_rows(
    rows: list[data.Row], tokenizer: PreTrainedTokenizerBase, cfg: TrainConfig
) -> list[dict[str, list[int]]]:
    out = []
    for row in rows:
        ws, ids = words.encode(tokenizer, row["text"])
        tags = word_tags(ws, row["spans"])
        for w in features(
            ids,
            tags,
            cfg.max_length,
            cfg.overlap,
            bos=tokenizer.bos_token_id,
            eos=tokenizer.eos_token_id,
        ):
            out.append({"input_ids": w.input_ids, "labels": w.labels})
    return out


def build_model(cfg: TrainConfig) -> PreTrainedModel:
    model: PreTrainedModel = AutoModelForTokenClassification.from_pretrained(
        cfg.model,
        num_labels=len(TAGS),
        id2label=dict(enumerate(TAGS)),
        label2id=TAG_ID,
        reference_compile=False,
        classifier_dropout=cfg.dropout,
        mlp_dropout=cfg.dropout,
        attention_dropout=cfg.dropout,
        embedding_dropout=cfg.dropout,
    )
    if cfg.layers is not None and cfg.layers < model.config.num_hidden_layers:
        model.model.layers = model.model.layers[: cfg.layers]
        model.config.num_hidden_layers = cfg.layers
    return model


def word_f1(eval_pred: EvalPrediction) -> dict[str, float]:
    """Micro F1 over the labelled words that are not O: the validation number to select on."""
    logits, labels = eval_pred
    pred = np.asarray(logits).argmax(-1)
    labels = np.asarray(labels)
    mask = labels != IGNORE
    pred, gold = pred[mask], labels[mask]
    o = TAG_ID["O"]
    tp = float(((pred == gold) & (gold != o)).sum())
    precision = tp / max(1.0, float((pred != o).sum()))
    recall = tp / max(1.0, float((gold != o).sum()))
    f1 = 2 * precision * recall / max(1e-9, precision + recall)
    return {
        "word_f1": round(f1, 4),
        "word_precision": round(precision, 4),
        "word_recall": round(recall, 4),
    }


def run(cfg: TrainConfig) -> Path:
    torch.manual_seed(cfg.seed)
    run_dir = new_run_dir(cfg.runs_dir, cfg.name)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(asdict(cfg)), "utf-8")
    train_rows = data.read_split("train", Path(cfg.data_dir))[: cfg.limit]
    val_rows = data.read_split("validation", Path(cfg.data_dir))
    tokenizer = AutoTokenizer.from_pretrained(cfg.model)
    train_set, val_set = (
        encode_rows(train_rows, tokenizer, cfg),
        encode_rows(val_rows, tokenizer, cfg),
    )
    print(f"train {len(train_rows)} texts / {len(train_set)} windows, validation {len(val_set)}")

    model = build_model(cfg)
    cuda = torch.cuda.is_available()
    args = TrainingArguments(
        output_dir=str(run_dir / "trainer"),
        num_train_epochs=cfg.epochs,
        learning_rate=cfg.learning_rate,
        per_device_train_batch_size=cfg.batch_size,
        per_device_eval_batch_size=cfg.eval_batch_size,
        warmup_ratio=cfg.warmup_ratio,
        weight_decay=cfg.weight_decay,
        bf16=cfg.bf16 and cuda,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="word_f1",
        logging_steps=cfg.logging_steps,
        report_to="none",
        seed=cfg.seed,
        dataloader_num_workers=0,
        use_cpu=not cuda,
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_set,
        eval_dataset=val_set,
        data_collator=DataCollatorForTokenClassification(tokenizer, label_pad_token_id=IGNORE),
        compute_metrics=word_f1,
    )
    t0 = time.time()
    trainer.train()
    seconds = time.time() - t0
    final = trainer.evaluate()

    trainer.save_model(str(run_dir / "model"))
    tokenizer.save_pretrained(str(run_dir / "model"))
    shutil.rmtree(run_dir / "trainer", ignore_errors=True)
    write_json(run_dir / "log_history.json", trainer.state.log_history)
    summary = {
        **asdict(cfg),
        "n_train_texts": len(train_rows),
        "n_train_windows": len(train_set),
        "n_validation_windows": len(val_set),
        "params": sum(p.numel() for p in model.parameters()),
        "train_seconds": round(seconds, 1),
        **{k.removeprefix("eval_"): v for k, v in final.items() if k.startswith("eval_word")},
    }
    write_json(run_dir / "summary.json", summary)
    print(f"done: validation word F1 {summary['word_f1']} -> {run_dir}")
    return run_dir


def main(argv: list[str] | None = None) -> None:
    prepare_console()
    p = parser(__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    a = p.parse_args(argv)
    run(load_config(TrainConfig, a.config, a.set))


if __name__ == "__main__":
    main()
