"""Load canonical class label maps stored alongside ONNX models in backend/models/."""

from __future__ import annotations

import json
from pathlib import Path

_DEFAULT_MODELS_DIR = Path(__file__).resolve().parents[2] / "models"


def load_labels(filename: str, model_dir: Path | None = None) -> list[str]:
    """Load label JSON from `model_dir` if present, otherwise from `backend/models/`."""
    candidates: list[Path] = []
    if model_dir is not None:
        candidates.append(model_dir / filename)
    if _DEFAULT_MODELS_DIR not in candidates:
        candidates.append(_DEFAULT_MODELS_DIR / filename)

    for path in candidates:
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, list) or not all(isinstance(item, str) for item in data):
                raise ValueError(f"Label file {path} must contain a JSON array of strings.")
            return data
    raise FileNotFoundError(f"Could not find label map '{filename}' in {[str(p) for p in candidates]}")
