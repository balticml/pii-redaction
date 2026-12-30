"""Configs: a dataclass filled from a YAML file in `configs/` plus command-line overrides."""

from __future__ import annotations

from dataclasses import fields
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar

import yaml

if TYPE_CHECKING:
    from _typeshed import DataclassInstance

T = TypeVar("T", bound="DataclassInstance")


def load_config(cls: type[T], path: str | Path, overrides: list[str] | None = None) -> T:
    """Build `cls` from a YAML file plus `key=value` overrides (YAML-typed).

    Unknown keys are an error, so a typo never falls back to a default.
    """
    raw: dict[str, Any] = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    for item in overrides or []:
        key, sep, value = item.partition("=")
        if not sep:
            raise ValueError(f"override must look like key=value, got {item!r}")
        raw[key.strip()] = yaml.safe_load(value)
    unknown = sorted(set(raw) - {f.name for f in fields(cls)})
    if unknown:
        raise ValueError(f"unknown config key(s): {unknown}")
    return cls(**raw)
