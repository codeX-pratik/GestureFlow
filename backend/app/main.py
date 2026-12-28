"""FastAPI entry point for GestureFlow Python ONNX inference API."""

from __future__ import annotations

import io
import logging
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, ImageOps, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool

from app.config import Settings
from app.schemas import DetectionResponseSchema, HealthResponseSchema, ModelsResponseSchema
from app.vision.engine import VisionEngine

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

ALLOWED_MIME_TYPES = {"image/jpeg", "image/jpg", "image/png", "image/webp"}
ALLOWED_IMAGE_FORMATS = {"JPEG", "PNG", "WEBP"}
MAX_IMAGE_PIXELS = 20_000_000
VALID_MODES = {"both", "gesture", "object"}


def _decode_and_detect(
    vision_engine: Any,
    raw: bytes,
    mode: str,
    confidence: float,
    iou: float,
) -> dict[str, Any]:
    with Image.open(io.BytesIO(raw)) as img:
        img_format = (img.format or "").upper()
        if img_format not in ALLOWED_IMAGE_FORMATS:
            raise HTTPException(
                status_code=415,
                detail=f"Unsupported image format '{img_format or 'unknown'}'. Upload JPEG, PNG, or WebP.",
            )
        if img.width * img.height > MAX_IMAGE_PIXELS:
            raise HTTPException(
                status_code=413,
                detail="Image resolution exceeds maximum allowed pixel count.",
            )
        img.load()
        rgb_image = ImageOps.exif_transpose(img).convert("RGB")
    return vision_engine.detect(rgb_image, mode=mode, confidence=confidence, iou=iou)


def create_app(settings: Settings | None = None, engine: Any | None = None) -> FastAPI:
    cfg = settings or Settings()
    vision_engine = engine if engine is not None else VisionEngine(
        model_dir=cfg.model_dir,
        intra_op_threads=cfg.ort_intra_op_threads,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if engine is None:
            try:
                vision_engine.load()
            except Exception as exc:  # pragma: no cover - defensive startup guard
                logger.exception("Failed loading ONNX models during startup: %s", exc)
        yield

    app = FastAPI(
        title="GestureFlow API",
        version="1.0.0",
        description="Lightweight ONNX Runtime inference API for YOLO11n objects and HaGRID YOLOX-Tiny gestures.",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(cfg.allowed_origins),
        allow_origin_regex=cfg.allowed_origin_regex,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    @app.get("/api/health", response_model=HealthResponseSchema)
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "modelsLoaded": bool(vision_engine.is_loaded),
            "runtime": "onnxruntime",
            "providers": list(vision_engine.providers),
            "models": dict(vision_engine.loaded_models),
        }

    @app.get("/api/models", response_model=ModelsResponseSchema)
    async def models() -> dict[str, Any]:
        return vision_engine.model_metadata()

    @app.post("/api/detect", response_model=DetectionResponseSchema)
    async def detect(
        file: UploadFile = File(...),
        mode: str = Form("both"),
        confidence: float = Form(0.45),
        iou: float = Form(0.45),
    ) -> dict[str, Any]:
        if mode not in VALID_MODES:
            raise HTTPException(status_code=400, detail=f"Invalid mode '{mode}'. Use both, gesture, or object.")
        if not (0.05 <= confidence <= 0.99):
            raise HTTPException(status_code=400, detail="confidence must be between 0.05 and 0.99.")
        if not (0.05 <= iou <= 0.95):
            raise HTTPException(status_code=400, detail="iou must be between 0.05 and 0.95.")

        content_type = (file.content_type or "").lower().split(";")[0].strip()
        if content_type not in ALLOWED_MIME_TYPES:
            raise HTTPException(
                status_code=415,
                detail=f"Unsupported file type '{content_type or 'unknown'}'. Upload JPEG, PNG, or WebP.",
            )

        raw = await file.read(cfg.max_upload_bytes + 1)
        if not raw:
            raise HTTPException(status_code=400, detail="Uploaded image file is empty.")
        if len(raw) > cfg.max_upload_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"Image exceeds maximum allowed size of {cfg.max_upload_mb} MB.",
            )

        need_object = mode in ("both", "object")
        need_gesture = mode in ("both", "gesture")
        loaded = vision_engine.loaded_models
        if (need_object and not loaded.get("object")) or (need_gesture and not loaded.get("gesture")):
            raise HTTPException(
                status_code=503,
                detail="Requested ONNX model is not loaded on the server yet. Run model provisioning or use On-Device mode.",
            )

        try:
            return await run_in_threadpool(_decode_and_detect, vision_engine, raw, mode, confidence, iou)
        except HTTPException:
            raise
        except Image.DecompressionBombError as exc:
            raise HTTPException(status_code=413, detail="Image exceeds safe decompression limits.") from exc
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise HTTPException(status_code=400, detail="Could not decode uploaded image.") from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    return app


app = create_app()
