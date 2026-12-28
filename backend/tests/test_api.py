"""Tests for FastAPI health, models, CORS, and image detection endpoints."""

from __future__ import annotations

import io
from typing import Any

from fastapi.testclient import TestClient
from PIL import Image

from app.config import Settings
from app.main import create_app


class FakeEngine:
    def __init__(self, loaded: bool = True) -> None:
        self._loaded = loaded
        self.providers = ["CPUExecutionProvider"]

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def loaded_models(self) -> dict[str, bool]:
        return {"object": self._loaded, "gesture": self._loaded}

    def load(self) -> None:
        pass

    def model_metadata(self) -> dict[str, Any]:
        return {
            "object": {
                "name": "YOLO11n (COCO)",
                "filename": "yolo11n.onnx",
                "task": "object",
                "inputSize": 416,
                "classCount": 80,
                "labels": [f"obj_{i}" for i in range(80)],
                "loaded": self._loaded,
            },
            "gesture": {
                "name": "YOLOX-Tiny (HaGRID)",
                "filename": "yolox_tiny_hagrid_fixed384.onnx",
                "task": "gesture",
                "inputSize": 384,
                "classCount": 18,
                "labels": [f"gest_{i}" for i in range(18)],
                "loaded": self._loaded,
            },
        }

    def detect(self, image: Image.Image, mode: str, confidence: float, iou: float) -> dict[str, Any]:
        if not self._loaded:
            raise RuntimeError("Models are not loaded.")
        w, h = image.size
        return {
            "mode": mode,
            "engine": "server",
            "image": {"width": w, "height": h},
            "inferenceMs": {"gesture": 18.2, "object": 24.5, "total": 42.7},
            "detections": [
                {
                    "id": "gesture-4-0",
                    "kind": "gesture",
                    "label": "like",
                    "classId": 4,
                    "confidence": 0.93,
                    "bbox": {"x": 0.1, "y": 0.2, "width": 0.3, "height": 0.4},
                }
            ],
        }


def _make_png_bytes(width: int = 64, height: int = 48) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color=(120, 140, 160)).save(buf, format="PNG")
    return buf.getvalue()


def test_health_and_detect_without_models() -> None:
    app = create_app(Settings(max_upload_mb=8), engine=FakeEngine(loaded=False))
    with TestClient(app) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        body = health.json()
        assert body["status"] == "ok"
        assert body["modelsLoaded"] is False

        resp = client.post(
            "/api/detect",
            files={"file": ("sample.png", _make_png_bytes(), "image/png")},
        )
        assert resp.status_code == 503


def test_models_metadata_endpoint() -> None:
    app = create_app(Settings(), engine=FakeEngine(loaded=True))
    with TestClient(app) as client:
        resp = client.get("/api/models")
        assert resp.status_code == 200
        data = resp.json()
        assert data["object"]["classCount"] == 80
        assert data["gesture"]["classCount"] == 18


def test_detect_returns_normalized_schema() -> None:
    app = create_app(Settings(), engine=FakeEngine(loaded=True))
    with TestClient(app) as client:
        resp = client.post(
            "/api/detect",
            files={"file": ("sample.png", _make_png_bytes(100, 80), "image/png")},
            data={"mode": "both", "confidence": "0.5", "iou": "0.45"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["mode"] == "both"
        assert data["engine"] == "server"
        assert data["image"] == {"width": 100, "height": 80}
        assert set(data["inferenceMs"].keys()) == {"gesture", "object", "total"}
        assert data["detections"][0]["label"] == "like"
        assert data["detections"][0]["confidence"] == 0.93


def test_detect_rejects_bad_uploads() -> None:
    app = create_app(Settings(max_upload_mb=1), engine=FakeEngine(loaded=True))
    with TestClient(app) as client:
        # Unsupported MIME
        r_mime = client.post("/api/detect", files={"file": ("notes.txt", b"hello", "text/plain")})
        assert r_mime.status_code == 415

        # Empty file
        r_empty = client.post("/api/detect", files={"file": ("empty.png", b"", "image/png")})
        assert r_empty.status_code == 400

        # Corrupt bytes
        r_corrupt = client.post("/api/detect", files={"file": ("bad.png", b"not-an-image", "image/png")})
        assert r_corrupt.status_code == 400

        # Oversized (>1 MB configured for test)
        big = b"0" * (1024 * 1024 + 16)
        r_big = client.post("/api/detect", files={"file": ("big.png", big, "image/png")})
        assert r_big.status_code == 413

        # Invalid mode
        r_mode = client.post(
            "/api/detect",
            files={"file": ("ok.png", _make_png_bytes(), "image/png")},
            data={"mode": "invalid"},
        )
        assert r_mode.status_code == 400


def test_cors_headers_present_for_allowed_origin() -> None:
    settings = Settings(allowed_origins=("https://gestureflow.vercel.app",))
    app = create_app(settings, engine=FakeEngine(loaded=True))
    with TestClient(app) as client:
        resp = client.get("/api/health", headers={"Origin": "https://gestureflow.vercel.app"})
        assert resp.status_code == 200
        assert resp.headers.get("access-control-allow-origin") == "https://gestureflow.vercel.app"


def test_detect_rejects_spoofed_mime_format() -> None:
    # Real BMP bytes claiming Content-Type: image/png must be rejected with 415
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), color=(0, 128, 255)).save(buf, format="BMP")
    app = create_app(Settings(), engine=FakeEngine(loaded=True))
    with TestClient(app) as client:
        resp = client.post(
            "/api/detect",
            files={"file": ("spoof.png", buf.getvalue(), "image/png")},
        )
        assert resp.status_code == 415


def test_detect_rejects_excessive_pixel_count(monkeypatch: Any) -> None:
    import app.main as main_mod

    monkeypatch.setattr(main_mod, "MAX_IMAGE_PIXELS", 1000)
    app = create_app(Settings(), engine=FakeEngine(loaded=True))
    with TestClient(app) as client:
        resp = client.post(
            "/api/detect",
            files={"file": ("huge.png", _make_png_bytes(64, 48), "image/png")},
        )
        assert resp.status_code == 413

