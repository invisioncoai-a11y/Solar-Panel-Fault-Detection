"""Safe read-only YAML reading and atomic text/JSON file writing helpers."""

import json
import os
from pathlib import Path
import tempfile
from typing import Any, Dict

import yaml


def load_yaml_dict(file_path: Path) -> Dict[str, Any]:
    """Load a YAML file safely and enforce a top-level mapping."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    if not path.is_file():
        raise ValueError(f"Configuration path is not a file: {path}")
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected top-level YAML mapping in {path}, got {type(data).__name__}.")
    return data


def atomic_write_text(file_path: Path, content: str, encoding: str = "utf-8") -> None:
    """Atomically write text to disk using a temporary file in the same directory."""
    target = Path(file_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.tmp_", dir=str(target.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding=encoding, newline="\n") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def atomic_write_json(file_path: Path, payload: Any, indent: int = 2) -> None:
    """Atomically serialize JSON payload to disk."""
    content = json.dumps(payload, indent=indent, ensure_ascii=False) + "\n"
    atomic_write_text(file_path, content)


def resolve_portable_path(raw_path: str | Path, project_root: Path) -> Path:
    """Resolve relative paths or legacy absolute workstation paths safely against project_root."""
    root = Path(project_root).resolve()
    p = Path(str(raw_path).strip())
    if not p.is_absolute():
        return (root / p).resolve()
    norm = str(raw_path).replace("\\", "/")
    for anchor in ("Results/", "dataset/", "Configuration/", "Models/", "Documentation/", "Scripts/"):
        if anchor in norm:
            return (root / norm[norm.index(anchor) :]).resolve()
    if p.exists():
        return p.resolve()
    return p
