"""Portable JSON configuration, resolved relative to the configuration file."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

PATH_FIELDS = {
    "data_dir", "out_dir", "project_root", "input_run_root", "symbol_map",
    "raw_count_csv", "clinical_metadata_csv", "geo_metadata_csv",
}
CONTROL_FIELDS = {"input_run_root", "symbol_map", "seeds", "device", "workflow"}


def load_config(path: str | Path) -> dict[str, Any]:
    path = Path(path).expanduser().resolve()
    with path.open(encoding="utf-8-sig") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise ValueError("Configuration must be a JSON object")
    result = dict(value)
    for key in PATH_FIELDS & result.keys():
        if not isinstance(result[key], str) or not result[key].strip():
            raise ValueError(f"{key} must be a nonempty path string")
        candidate = Path(result[key]).expanduser()
        result[key] = str((path.parent / candidate).resolve() if not candidate.is_absolute() else candidate.resolve())
    if "seeds" in result:
        seeds = result["seeds"]
        if not isinstance(seeds, list) or not seeds or any(type(x) is not int or x < 0 for x in seeds):
            raise ValueError("seeds must be a nonempty list of nonnegative integers")
        if seeds[0] != 42 or len(set(seeds)) != len(seeds):
            raise ValueError("Nested seeds must start with 42 and contain no duplicates")
    if result.get("device", "cpu") not in {"cpu", "cuda", "auto"}:
        raise ValueError("device must be cpu, cuda, or auto")
    return result


def configure_engine(engine, values: dict[str, Any]):
    from dataclasses import fields

    cfg = engine.Config()
    accepted = {field.name for field in fields(cfg)}
    extra_paths = {"raw_count_csv", "clinical_metadata_csv", "geo_metadata_csv"}
    unknown = set(values) - accepted - CONTROL_FIELDS - extra_paths
    if unknown:
        raise ValueError(f"Unknown configuration options: {sorted(unknown)}")
    for key, value in values.items():
        if key in accepted or key in extra_paths:
            default = getattr(cfg, key, None)
            setattr(cfg, key, tuple(value) if isinstance(default, tuple) and isinstance(value, list) else value)
    engine.configure(cfg, device=values.get("device", "cpu"))
    return cfg
