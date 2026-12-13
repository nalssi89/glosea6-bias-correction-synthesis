"""Configuration loading and hashing utilities."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import yaml

GEMINI_ROOT = Path(__file__).resolve().parents[2]


def load_yaml(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.is_absolute():
        p = GEMINI_ROOT / p
    with p.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_yaml(data: dict[str, Any], path: str | Path) -> Path:
    p = Path(path)
    if not p.is_absolute():
        p = GEMINI_ROOT / p
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, allow_unicode=True, sort_keys=False)
    return p


def load_experiment_config(path: str | Path = "configs/experiment.yaml") -> dict[str, Any]:
    cfg = load_yaml(path)
    resolved_paths: dict[str, Path] = {}
    for k, v in cfg["paths"].items():
        p = Path(v)
        if not p.is_absolute():
            p = (GEMINI_ROOT / p).resolve()
        resolved_paths[k] = p
    cfg["resolved_paths"] = resolved_paths
    return cfg


def load_selection_rule(path: str | Path = "configs/selection_rule.yaml") -> dict[str, Any]:
    return load_yaml(path)


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_dict(obj: Any) -> str:
    payload = yaml.safe_dump(obj, allow_unicode=True, sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()
