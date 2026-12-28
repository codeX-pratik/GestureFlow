"""ONNX Runtime inference engine loading YOLO11n and HaGRID YOLOX-Tiny."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

from app.vision.decoders import decode_yolo11, decode_yolox
from app.vision.labels import load_labels
from app.vision.preprocess import preprocess_image

logger = logging.getLogger(__name__)

OBJECT_MODEL_FILE = "yolo11n.onnx"
GESTURE_MODEL_FILE = "yolox_tiny_hagrid_fixed384.onnx"


def _infer_square_input_size(session: Any, default_size: int) -> int:
    shape = session.get_inputs()[0].shape
    if len(shape) == 4 and isinstance(shape[2], int) and shape[2] > 0:
        return int(shape[2])
    return default_size


class VisionEngine:
    """Manages CPU ONNX Runtime sessions with low memory usage for Render free tier."""

    def __init__(self, model_dir: Path, intra_op_threads: int = 2) -> None:
        self.model_dir = Path(model_dir)
        self.intra_op_threads = max(1, intra_op_threads)
        self.object_labels = load_labels("coco80.json", self.model_dir)
        self.gesture_labels = load_labels("hagrid18.json", self.model_dir)

        self._object_session: Any = None
        self._gesture_session: Any = None
        self.object_input_size = 416
        self.gesture_input_size = 384
        self.providers: list[str] = ["CPUExecutionProvider"]

    @property
    def is_loaded(self) -> bool:
        return self._object_session is not None and self._gesture_session is not None

    @property
    def loaded_models(self) -> dict[str, bool]:
        return {
            "object": self._object_session is not None,
            "gesture": self._gesture_session is not None,
        }

    def load(self) -> None:
        """Load available ONNX models once at startup without crashing if absent."""
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = self.intra_op_threads
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        object_path = self.model_dir / OBJECT_MODEL_FILE
        gesture_path = self.model_dir / GESTURE_MODEL_FILE

        if object_path.exists():
            self._object_session = ort.InferenceSession(
                str(object_path),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            self.object_input_size = _infer_square_input_size(self._object_session, 416)
            self.providers = list(self._object_session.get_providers())
            logger.info("Loaded %s (input=%dx%d)", object_path.name, self.object_input_size, self.object_input_size)
        else:
            logger.warning("Missing object model: %s", object_path)

        if gesture_path.exists():
            self._gesture_session = ort.InferenceSession(
                str(gesture_path),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            self.gesture_input_size = _infer_square_input_size(self._gesture_session, 384)
            self.providers = list(self._gesture_session.get_providers())
            logger.info("Loaded %s (input=%dx%d)", gesture_path.name, self.gesture_input_size, self.gesture_input_size)
        else:
            logger.warning("Missing gesture model: %s", gesture_path)

    def model_metadata(self) -> dict[str, Any]:
        return {
            "object": {
                "name": "YOLO11n (COCO)",
                "filename": OBJECT_MODEL_FILE,
                "task": "object",
                "inputSize": self.object_input_size,
                "classCount": len(self.object_labels),
                "labels": self.object_labels,
                "loaded": self._object_session is not None,
            },
            "gesture": {
                "name": "YOLOX-Tiny (HaGRID)",
                "filename": GESTURE_MODEL_FILE,
                "task": "gesture",
                "inputSize": self.gesture_input_size,
                "classCount": len(self.gesture_labels),
                "labels": self.gesture_labels,
                "loaded": self._gesture_session is not None,
            },
        }

    def detect(
        self,
        image: Image.Image,
        mode: str = "both",
        confidence: float = 0.45,
        iou: float = 0.45,
    ) -> dict[str, Any]:
        if mode not in ("both", "gesture", "object"):
            raise ValueError(f"Invalid mode: {mode}")

        need_object = mode in ("both", "object")
        need_gesture = mode in ("both", "gesture")

        if need_object and self._object_session is None:
            raise RuntimeError("Object detection model is not loaded on the server.")
        if need_gesture and self._gesture_session is None:
            raise RuntimeError("Gesture recognition model is not loaded on the server.")

        transposed = ImageOps.exif_transpose(image).convert("RGB")
        orig_w, orig_h = transposed.size

        detections: list[dict[str, Any]] = []
        object_ms: float | None = None
        gesture_ms: float | None = None
        t_total_start = time.perf_counter()

        if need_object and self._object_session is not None:
            t0 = time.perf_counter()
            tensor, meta = preprocess_image(
                transposed,
                target_size=self.object_input_size,
                normalize=True,
                center_pad=True,
            )
            input_name = self._object_session.get_inputs()[0].name
            outputs = self._object_session.run(None, {input_name: tensor})
            obj_dets = decode_yolo11(
                np.asarray(outputs[0]),
                meta,
                self.object_labels,
                conf_threshold=confidence,
                iou_threshold=iou,
            )
            detections.extend(obj_dets)
            object_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        if need_gesture and self._gesture_session is not None:
            t0 = time.perf_counter()
            tensor, meta = preprocess_image(
                transposed,
                target_size=self.gesture_input_size,
                normalize=True,
                center_pad=False,
            )
            input_name = self._gesture_session.get_inputs()[0].name
            outputs = self._gesture_session.run(None, {input_name: tensor})
            gest_dets = decode_yolox(
                np.asarray(outputs[0]),
                meta,
                self.gesture_labels,
                conf_threshold=confidence,
                iou_threshold=iou,
            )
            detections.extend(gest_dets)
            gesture_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        detections.sort(key=lambda d: d["confidence"], reverse=True)
        total_ms = round((time.perf_counter() - t_total_start) * 1000.0, 2)

        return {
            "mode": mode,
            "engine": "server",
            "image": {"width": orig_w, "height": orig_h},
            "inferenceMs": {
                "gesture": gesture_ms,
                "object": object_ms,
                "total": total_ms,
            },
            "detections": detections,
        }
