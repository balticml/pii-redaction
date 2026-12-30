from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest

from pii_redaction.config import load_config


@dataclass
class Config:
    name: str = "x"
    epochs: int = 1
    rate: float = 1e-3


@pytest.fixture
def config_file(tmp_path: Path) -> Path:
    path = tmp_path / "c.yaml"
    path.write_text("name: demo\nepochs: 3\n", encoding="utf-8")
    return path


def test_file_values_replace_defaults(config_file: Path) -> None:
    assert load_config(Config, config_file) == Config(name="demo", epochs=3)


def test_overrides_are_yaml_typed_and_win_over_the_file(config_file: Path) -> None:
    cfg = load_config(Config, config_file, ["epochs=5", "rate=0.5"])
    assert (cfg.epochs, cfg.rate) == (5, 0.5)


def test_unknown_key_is_an_error(config_file: Path) -> None:
    with pytest.raises(ValueError, match="unknown config key"):
        load_config(Config, config_file, ["nope=1"])


def test_override_without_equals_is_an_error(config_file: Path) -> None:
    with pytest.raises(ValueError, match="key=value"):
        load_config(Config, config_file, ["epochs"])
