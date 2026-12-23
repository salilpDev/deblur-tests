"""YAML config loading with dotted CLI overrides."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Iterable

import yaml


def deep_update(base: dict, update: dict) -> dict:
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            deep_update(base[key], value)
        else:
            base[key] = copy.deepcopy(value)
    return base


def apply_override(cfg: dict, override: str) -> None:
    """Apply one 'a.b.c=value' override; value is parsed as YAML (numbers, lists, bools)."""
    if "=" not in override:
        raise ValueError(f"Override must look like key=value, got: {override!r}")
    key, raw = override.split("=", 1)
    parts = key.strip().split(".")
    node = cfg
    for part in parts[:-1]:
        node = node.setdefault(part, {})
    value = yaml.safe_load(raw)
    if isinstance(value, str):  # YAML 1.1 reads "2e-4" as a string; accept it as a float
        try:
            value = float(value)
        except ValueError:
            pass
    node[parts[-1]] = value


def load_config(path: str | Path, overrides: Iterable[str] = (), quick: bool = False) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    quick_cfg = cfg.pop("quick", None)
    if quick and quick_cfg:
        deep_update(cfg, quick_cfg)
    for ov in overrides:
        apply_override(cfg, ov)
    return cfg


def save_config(cfg: dict, path: str | Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
