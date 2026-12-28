"""Decoders for YOLO11n (COCO 80) and HaGRID YOLOX-Tiny (18 gestures) ONNX outputs."""

from __future__ import annotations

import numpy as np

from app.vision.nms import nms_per_class
from app.vision.preprocess import LetterboxMeta, unletterbox_to_normalized


def _build_detections(
    boxes_xyxy: np.ndarray,
    scores: np.ndarray,
    class_ids: np.ndarray,
    kept_indices: list[int],
    meta: LetterboxMeta,
    labels: list[str],
    kind: str,
) -> list[dict]:
    detections: list[dict] = []
    for rank, idx in enumerate(kept_indices):
        cls_id = int(class_ids[idx])
        label = labels[cls_id] if 0 <= cls_id < len(labels) else f"class_{cls_id}"
        if kind == "gesture" and label == "no_gesture":
            continue
        x1, y1, x2, y2 = (float(v) for v in boxes_xyxy[idx])
        bbox = unletterbox_to_normalized(x1, y1, x2, y2, meta)
        if bbox["width"] <= 0.0 or bbox["height"] <= 0.0:
            continue
        detections.append(
            {
                "id": f"{kind}-{cls_id}-{rank}",
                "kind": kind,
                "label": label,
                "classId": cls_id,
                "confidence": round(float(scores[idx]), 4),
                "bbox": bbox,
            }
        )
    detections.sort(key=lambda d: d["confidence"], reverse=True)
    return detections


def decode_yolo11(
    output: np.ndarray,
    meta: LetterboxMeta,
    labels: list[str],
    conf_threshold: float = 0.45,
    iou_threshold: float = 0.45,
) -> list[dict]:
    """Decode YOLO11 ONNX output `(1, 4+C, N)` (or `(1, N, 4+C)`) to normalized detections."""
    preds = np.squeeze(output, axis=0) if output.ndim == 3 else output
    if preds.ndim != 2:
        raise ValueError(f"Expected 2D/3D YOLO11 output, got shape {output.shape}")

    num_attrs = 4 + len(labels)
    if preds.shape[0] == num_attrs and preds.shape[1] != num_attrs:
        preds = preds.T  # -> (N, 4+C)
    elif preds.shape[1] != num_attrs and preds.shape[0] < preds.shape[1]:
        preds = preds.T

    if preds.shape[0] == 0:
        return []

    class_scores = preds[:, 4:]
    class_ids = np.argmax(class_scores, axis=1)
    scores = class_scores[np.arange(preds.shape[0]), class_ids]

    mask = scores >= conf_threshold
    if not np.any(mask):
        return []

    filtered = preds[mask]
    scores = scores[mask]
    class_ids = class_ids[mask]

    cx, cy, w, h = filtered[:, 0], filtered[:, 1], filtered[:, 2], filtered[:, 3]
    boxes_xyxy = np.stack([cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0], axis=1)

    kept = nms_per_class(boxes_xyxy, scores, class_ids, iou_threshold=iou_threshold)
    return _build_detections(boxes_xyxy, scores, class_ids, kept, meta, labels, kind="object")


def _build_yolox_grids(target_size: int, strides: tuple[int, ...] = (8, 16, 32)) -> tuple[np.ndarray, np.ndarray]:
    grids: list[np.ndarray] = []
    expanded_strides: list[np.ndarray] = []
    for stride in strides:
        hsize = target_size // stride
        wsize = target_size // stride
        yv, xv = np.meshgrid(np.arange(hsize), np.arange(wsize), indexing="ij")
        grid = np.stack((xv, yv), axis=2).reshape(-1, 2).astype(np.float32)
        grids.append(grid)
        expanded_strides.append(np.full((grid.shape[0], 1), float(stride), dtype=np.float32))
    return np.concatenate(grids, axis=0), np.concatenate(expanded_strides, axis=0)


def _should_use_predecoded(preds: np.ndarray, target_size: int, strides: tuple[int, ...] = (8, 16, 32)) -> bool:
    expected_anchors = sum((target_size // s) ** 2 for s in strides)
    if preds.shape[0] != expected_anchors:
        return True
    # Raw YOLOX grid outputs small offsets (typically in [-2, 3]) and log-scale widths.
    # Pre-decoded outputs already hold pixel centers/sizes in [0, target_size].
    max_coord = float(np.max(np.abs(preds[:, :4])))
    return max_coord > 16.0


def decode_yolox(
    output: np.ndarray,
    meta: LetterboxMeta,
    labels: list[str],
    conf_threshold: float = 0.45,
    iou_threshold: float = 0.45,
    decoded: bool | None = None,
    strides: tuple[int, ...] = (8, 16, 32),
) -> list[dict]:
    """Decode YOLOX-Tiny HaGRID output `(1, N, 5+C)` (raw stride grid or pre-decoded)."""
    preds = np.squeeze(output, axis=0) if output.ndim == 3 else output
    if preds.ndim != 2 or preds.shape[1] < 6:
        raise ValueError(f"Expected 2D/3D YOLOX output (N, 5+C), got shape {output.shape}")

    if preds.shape[0] == 0:
        return []

    preds = preds.astype(np.float32, copy=True)
    is_decoded = _should_use_predecoded(preds, meta.target_size, strides) if decoded is None else decoded

    if not is_decoded:
        expected_anchors = sum((meta.target_size // s) ** 2 for s in strides)
        if preds.shape[0] != expected_anchors:
            raise ValueError(
                f"Cannot apply YOLOX grid decode: got {preds.shape[0]} anchors, expected {expected_anchors}."
            )
        grids, expanded_strides = _build_yolox_grids(meta.target_size, strides)
        preds[:, :2] = (preds[:, :2] + grids) * expanded_strides
        preds[:, 2:4] = np.exp(np.clip(preds[:, 2:4], -10.0, 10.0)) * expanded_strides

    objectness = preds[:, 4:5]
    class_probs = preds[:, 5:]
    scores_matrix = objectness * class_probs

    class_ids = np.argmax(scores_matrix, axis=1)
    scores = scores_matrix[np.arange(preds.shape[0]), class_ids]

    mask = scores >= conf_threshold
    if not np.any(mask):
        return []

    filtered = preds[mask]
    scores = scores[mask]
    class_ids = class_ids[mask]

    cx, cy, w, h = filtered[:, 0], filtered[:, 1], filtered[:, 2], filtered[:, 3]
    boxes_xyxy = np.stack([cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0], axis=1)

    kept = nms_per_class(boxes_xyxy, scores, class_ids, iou_threshold=iou_threshold)
    return _build_detections(boxes_xyxy, scores, class_ids, kept, meta, labels, kind="gesture")
