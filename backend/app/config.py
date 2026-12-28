"""Environment-driven settings for the GestureFlow FastAPI backend."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

_BACKEND_DIR = Path(__file__).resolve().parent.parent


def _parse_origins(raw: str) -> tuple[str, ...]:
    return tuple(item.strip() for item in raw.split(",") if item.strip())


@dataclass(frozen=True)
class Settings:
    model_dir: Path = field(
        default_factory=lambda: Path(os.getenv("MODEL_DIR", str(_BACKEND_DIR / "models")))
    )
    max_upload_mb: int = field(default_factory=lambda: int(os.getenv("MAX_UPLOAD_MB", "8")))
    allowed_origins: tuple[str, ...] = field(
        default_factory=lambda: _parse_origins(
            os.getenv("ALLOWED_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173")
        )
    )
    allowed_origin_regex: str | None = field(
        default_factory=lambda: os.getenv("ALLOWED_ORIGIN_REGEX", r"^https://.*\.vercel\.app$") or None
    )
    ort_intra_op_threads: int = field(
        default_factory=lambda: int(os.getenv("ORT_INTRA_OP_THREADS", "2"))
    )

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024
