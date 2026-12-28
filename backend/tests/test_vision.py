"""Tests for backend vision preprocessing, NMS, and YOLO11/YOLOX decoders."""

from __future__ import annotations

import numpy as np
from PIL import Image

from app.vision.decoders import decode_yolo11, decode_yolox
from app.vision.labels import load_labels
from app.vision.nms import nms_per_class
from app.vision.preprocess import LetterboxMeta, preprocess_image


def test_preprocess_ranges_distinct() -> None:
    img = Image.new("RGB", (640, 480), color=(200, 100, 50))

    yolo_tensor, yolo_meta = preprocess_image(img, target_size=416, normalize=True, center_pad=True)
    yolox_tensor, yolox_meta = preprocess_image(img, target_size=384, normalize=False, center_pad=False)

    assert yolo_tensor.shape == (1, 3, 416, 416)
    assert yolo_tensor.dtype == np.float32
    assert 0.0 <= float(yolo_tensor.min()) and float(yolo_tensor.max()) <= 1.0
    assert np.isclose(float(yolo_tensor[0, 0, 208, 208]), 200.0 / 255.0, atol=0.01)
    assert yolo_meta.pad_y > 0

    assert yolox_tensor.shape == (1, 3, 384, 384)
    assert yolox_tensor.dtype == np.float32
    assert float(yolox_tensor.max()) > 100.0
    assert np.isclose(float(yolox_tensor[0, 0, 10, 10]), 200.0, atol=1.0)
    # Top-left anchor padding keeps pad_x == 0 and pad_y == 0
    assert yolox_meta.pad_x == 0.0
    assert yolox_meta.pad_y == 0.0
    # Bottom padding should be gray 114
    assert np.isclose(float(yolox_tensor[0, 0, 380, 10]), 114.0, atol=1.0)


def test_exif_transpose_and_portrait_unletterbox() -> None:
    # Create landscape 600x300 with EXIF orientation=6 (90° CW -> becomes 300x600 portrait)
    base = Image.new("RGB", (600, 300), color=(10, 200, 30))
    exif = Image.Exif()
    exif[274] = 6  # Orientation tag

    import io

    buf = io.BytesIO()
    base.save(buf, format="JPEG", exif=exif.tobytes())
    buf.seek(0)
    img = Image.open(buf)

    _, center_meta = preprocess_image(img, target_size=416, normalize=True, center_pad=True)
    assert center_meta.orig_w == 300
    assert center_meta.orig_h == 600
    assert center_meta.pad_x > 0
    assert center_meta.pad_y == 0

    _, tl_meta = preprocess_image(img, target_size=384, normalize=False, center_pad=False)
    assert tl_meta.orig_w == 300
    assert tl_meta.orig_h == 600
    assert tl_meta.pad_x == 0.0
    assert tl_meta.pad_y == 0.0


def test_nms_per_class_keeps_distinct_classes() -> None:
    boxes = np.array(
        [
            [10.0, 10.0, 100.0, 100.0],
            [12.0, 12.0, 98.0, 98.0],  # same class as #0 -> suppressed
            [10.0, 10.0, 100.0, 100.0],  # different class -> kept
        ],
        dtype=np.float32,
    )
    scores = np.array([0.9, 0.7, 0.85], dtype=np.float32)
    class_ids = np.array([1, 1, 2], dtype=np.int64)

    keep = nms_per_class(boxes, scores, class_ids, iou_threshold=0.45)
    assert keep == [0, 2]


def test_decode_yolo11_synthetic() -> None:
    labels = ["person", "cup", "cell phone"]
    # Build (1, 4 + 3, 3) output: 3 candidate boxes
    output = np.zeros((1, 7, 3), dtype=np.float32)
    # Candidate 0: high-conf "cup" centered at (208, 208) size (100, 100)
    output[0, :4, 0] = [208.0, 208.0, 100.0, 100.0]
    output[0, 5, 0] = 0.88
    # Candidate 1: higher-conf "person"
    output[0, :4, 1] = [104.0, 104.0, 80.0, 120.0]
    output[0, 4, 1] = 0.94
    # Candidate 2: below-threshold noise
    output[0, :4, 2] = [300.0, 300.0, 50.0, 50.0]
    output[0, 6, 2] = 0.20

    meta = LetterboxMeta(orig_w=416, orig_h=416, scale=1.0, pad_x=0.0, pad_y=0.0, target_size=416)
    detections = decode_yolo11(output, meta, labels, conf_threshold=0.45, iou_threshold=0.45)

    assert len(detections) == 2
    assert detections[0]["label"] == "person"
    assert detections[0]["kind"] == "object"
    assert np.isclose(detections[0]["confidence"], 0.94, atol=1e-4)
    assert detections[1]["label"] == "cup"
    assert np.isclose(detections[1]["bbox"]["x"], 158.0 / 416.0, atol=1e-3)
    assert np.isclose(detections[1]["bbox"]["y"], 158.0 / 416.0, atol=1e-3)
    assert np.isclose(detections[1]["bbox"]["width"], 100.0 / 416.0, atol=1e-3)
    assert np.isclose(detections[1]["bbox"]["height"], 100.0 / 416.0, atol=1e-3)


def test_decode_yolox_raw_grid_and_predecoded() -> None:
    labels = load_labels("hagrid18.json")
    assert len(labels) == 19
    assert labels.index("no_gesture") == 6
    like_idx = labels.index("like")

    meta = LetterboxMeta(orig_w=384, orig_h=384, scale=1.0, pad_x=0.0, pad_y=0.0, target_size=384)

    # Pre-decoded path: (1, 2, 5 + 19)
    predecoded = np.zeros((1, 2, 24), dtype=np.float32)
    predecoded[0, 0, :5] = [192.0, 192.0, 96.0, 96.0, 0.95]
    predecoded[0, 0, 5 + like_idx] = 0.90  # score = 0.855
    predecoded[0, 1, :5] = [50.0, 50.0, 40.0, 40.0, 0.50]
    predecoded[0, 1, 5 + like_idx] = 0.50  # score = 0.25 -> filtered out

    dets_pre = decode_yolox(predecoded, meta, labels, conf_threshold=0.45, iou_threshold=0.45, decoded=True)
    assert len(dets_pre) == 1
    assert dets_pre[0]["label"] == "like"
    assert dets_pre[0]["kind"] == "gesture"
    assert np.isclose(dets_pre[0]["confidence"], 0.95 * 0.90, atol=1e-3)
    assert np.isclose(dets_pre[0]["bbox"]["x"], 144.0 / 384.0, atol=1e-3)

    # Raw grid path: 384/8=48 -> 2304, 384/16=24 -> 576, 384/32=12 -> 144 => total 3024 anchors
    raw = np.zeros((1, 3024, 24), dtype=np.float32)
    # Place prediction at grid cell (col=10, row=10) on stride=8 (index = 10*48 + 10 = 490)
    idx = 10 * 48 + 10
    raw[0, idx, 0] = 0.5  # cx = (10 + 0.5) * 8 = 84
    raw[0, idx, 1] = 0.5  # cy = (10 + 0.5) * 8 = 84
    raw[0, idx, 2] = float(np.log(8.0))  # w = 8 * 8 = 64
    raw[0, idx, 3] = float(np.log(8.0))  # h = 8 * 8 = 64
    raw[0, idx, 4] = 0.9
    raw[0, idx, 5 + like_idx] = 0.85

    dets_raw = decode_yolox(raw, meta, labels, conf_threshold=0.45, iou_threshold=0.45, decoded=False)
    assert len(dets_raw) == 1
    assert dets_raw[0]["label"] == "like"
    assert np.isclose(dets_raw[0]["bbox"]["width"], 64.0 / 384.0, atol=1e-3)

    # Verify no_gesture is filtered out
    ng_idx = labels.index("no_gesture")
    ng = np.zeros((1, 1, 24), dtype=np.float32)
    ng[0, 0, :5] = [192.0, 192.0, 96.0, 96.0, 0.99]
    ng[0, 0, 5 + ng_idx] = 0.99
    assert decode_yolox(ng, meta, labels, conf_threshold=0.45, iou_threshold=0.45, decoded=True) == []


def test_decode_returns_empty_below_threshold() -> None:
    meta = LetterboxMeta(orig_w=416, orig_h=416, scale=1.0, pad_x=0.0, pad_y=0.0, target_size=416)
    output = np.zeros((1, 84, 5), dtype=np.float32)
    assert decode_yolo11(output, meta, load_labels("coco80.json"), conf_threshold=0.45, iou_threshold=0.45) == []
