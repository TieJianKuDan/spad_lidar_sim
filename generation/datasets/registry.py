"""Load dataset adapters by module name."""

from importlib import import_module
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def get_dataset(name):
    if not name.isidentifier() or name.startswith("_"):
        raise ValueError(f"Invalid dataset name: {name}")
    try:
        module = import_module(f"generation.datasets.{name}")
    except ModuleNotFoundError as exc:
        if exc.name == f"generation.datasets.{name}":
            raise ValueError(f"Unknown dataset: {name}") from exc
        raise
    for attribute in ("DEFAULT_SOURCE", "DEPTH_RANGE", "load_frame"):
        if not hasattr(module, attribute):
            raise ValueError(f"Dataset {name} must define {attribute}")
    return module


def source_path(adapter, source):
    return Path(source).resolve() if source is not None else (ROOT / adapter.DEFAULT_SOURCE).resolve()
