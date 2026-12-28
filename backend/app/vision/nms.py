"""Per-class Non-Maximum Suppression (NMS) in NumPy."""

from __future__ import annotations

import numpy as np


def nms_per_class(
    boxes: np.ndarray,
    scores: np.ndarray,
    class_ids: np.ndarray,
    iou_threshold: float = 0.45,
) -> list[int]:
    """Return kept indices sorted by descending score using class-aware NMS.

    `boxes` has shape (M, 4) with `[x1, y1, x2, y2]` coordinates.
    """
    if boxes.shape[0] == 0:
        return []

    kept: list[int] = []
    unique_classes = np.unique(class_ids)

    for cls in unique_classes:
        cls_indices = np.where(class_ids == cls)[0]
        cls_boxes = boxes[cls_indices]
        cls_scores = scores[cls_indices]

        order = cls_scores.argsort()[::-1]
        x1 = cls_boxes[:, 0]
        y1 = cls_boxes[:, 1]
        x2 = cls_boxes[:, 2]
        y2 = cls_boxes[:, 3]
        areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)

        while order.size > 0:
            i = order[0]
            kept.append(int(cls_indices[i]))
            if order.size == 1:
                break

            rest = order[1:]
            xx1 = np.maximum(x1[i], x1[rest])
            yy1 = np.maximum(y1[i], y1[rest])
            xx2 = np.minimum(x2[i], x2[rest])
            yy2 = np.minimum(y2[i], y2[rest])

            inter_w = np.maximum(0.0, xx2 - xx1)
            inter_h = np.maximum(0.0, yy2 - yy1)
            inter = inter_w * inter_h
            union = areas[i] + areas[rest] - inter
            iou = np.where(union > 0.0, inter / union, 0.0)

            order = rest[iou <= iou_threshold]

    kept.sort(key=lambda idx: float(scores[idx]), reverse=True)
    return kept
