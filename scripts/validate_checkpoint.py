#!/usr/bin/env python3
"""Validate a Hugging Face snapshot before TensorFold tries to open it.

Usage: python3 scripts/validate_checkpoint.py SNAPSHOT [cascade_3|drafter]

The Cascade-3 validator checks the config, tokenizer, index, and every shard
referenced by the index. A snapshot with config but missing shards is invalid.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys


def require_file(root: Path, relative: str, errors: list[str]) -> Path | None:
    path = root / relative
    if not path.is_file():
        errors.append(f"missing file: {relative}")
        return None
    if path.stat().st_size == 0:
        errors.append(f"empty file: {relative}")
        return None
    return path


def load_json(path: Path, label: str, errors: list[str]) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        errors.append(f"invalid {label}: {exc}")
        return {}
    if not isinstance(value, dict):
        errors.append(f"invalid {label}: expected a JSON object")
        return {}
    return value


def validate_cascade_3(root: Path) -> list[str]:
    errors: list[str] = []
    config_path = require_file(root, "config.json", errors)
    require_file(root, "tokenizer.json", errors)
    require_file(root, "tokenizer_config.json", errors)
    index_path = require_file(root, "model.safetensors.index.json", errors)
    if config_path is not None:
        config = load_json(config_path, "config.json", errors)
        model_type = config.get("model_type")
        if model_type != "nemotron_h":
            errors.append(f"unexpected model_type in config.json: {model_type!r}")

    index = load_json(index_path, "checkpoint index", errors) if index_path is not None else {}
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        errors.append("checkpoint index has no non-empty weight_map")
        return errors

    raw_shards = list(weight_map.values())
    for shard in raw_shards:
        if not isinstance(shard, str) or not shard:
            errors.append(f"invalid shard entry in weight_map: {shard!r}")
    shards = sorted({shard for shard in raw_shards if isinstance(shard, str) and shard})
    for shard in shards:
        relative = Path(shard)
        if relative.is_absolute() or ".." in relative.parts:
            errors.append(f"unsafe shard path in weight_map: {shard}")
            continue
        require_file(root, shard, errors)
    if not shards:
        errors.append("checkpoint index references no shards")
    return errors


def validate_drafter(root: Path) -> list[str]:
    errors: list[str] = []
    config_path = require_file(root, "config.json", errors)
    require_file(root, "model.safetensors", errors)
    if config_path is not None:
        load_json(config_path, "drafter config.json", errors)
    return errors


def main() -> int:
    if len(sys.argv) not in (2, 3):
        print(__doc__.strip(), file=sys.stderr)
        return 2
    root = Path(sys.argv[1])
    kind = sys.argv[2] if len(sys.argv) == 3 else "cascade_3"
    if not root.is_dir():
        print(f"ERROR: snapshot is not a directory: {root}", file=sys.stderr)
        return 1
    if kind == "cascade_3":
        errors = validate_cascade_3(root)
    elif kind == "drafter":
        errors = validate_drafter(root)
    else:
        print(f"Unknown checkpoint kind: {kind}", file=sys.stderr)
        return 2
    if errors:
        for error in errors:
            print(f"ERROR: {error}", file=sys.stderr)
        return 1
    print(f"OK: {kind} snapshot is complete: {root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
