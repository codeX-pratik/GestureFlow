"""One-time dev-only exporter for fixed-shape YOLO11n ONNX into backend/models/.

Install dev dependencies only on your local machine (NEVER in backend/requirements.txt):
    pip install ultralytics onnx

Usage:
    python scripts/export_yolo11n.py --imgsz 416 --opset 17
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
BACKEND_MODELS_DIR = BACKEND_DIR / "models"
OUTPUT_FILENAME = "yolo11n.onnx"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description="Export fixed-shape YOLO11n ONNX into backend/models/.")
    parser.add_argument("--weights", default="yolo11n.pt", help="Ultralytics weights name or path.")
    parser.add_argument("--imgsz", type=int, default=416, help="Square input size (416 or 640).")
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset version.")
    parser.add_argument("--no-simplify", action="store_true", help="Disable onnxslim simplification.")
    args = parser.parse_args()

    try:
        from ultralytics import YOLO  # type: ignore import-not-found
    except ImportError:
        print(
            "ERROR: ultralytics is not installed. Run `pip install ultralytics onnx` in a dev environment "
            "(do NOT add it to backend/requirements.txt).",
            file=sys.stderr,
        )
        return 1

    print(f"Exporting {args.weights} at imgsz={args.imgsz}, opset={args.opset}, dynamic=False...")
    model = YOLO(args.weights)
    exported_path = Path(
        model.export(
            format="onnx",
            imgsz=args.imgsz,
            opset=args.opset,
            dynamic=False,
            simplify=not args.no_simplify,
        )
    )

    BACKEND_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    dest = BACKEND_MODELS_DIR / OUTPUT_FILENAME
    shutil.copy2(exported_path, dest)
    print(f"Saved {OUTPUT_FILENAME} -> {dest}")
    print(f"SHA-256 ({OUTPUT_FILENAME}): {sha256_file(dest)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
