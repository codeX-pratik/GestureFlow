"""Quick sanity / parity checker for the GestureFlow Python VisionEngine.

Usage:
    python scripts/check_parity.py --image path/to/test.jpg --mode both
    python scripts/check_parity.py  # runs on a synthetic RGB image if models exist
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from PIL import Image  # noqa: E402

from app.vision.engine import VisionEngine  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect VisionEngine ONNX output schema.")
    parser.add_argument("--image", type=Path, default=None, help="Optional path to a test image.")
    parser.add_argument("--mode", choices=("both", "gesture", "object"), default="both")
    parser.add_argument("--confidence", type=float, default=0.45)
    parser.add_argument("--iou", type=float, default=0.45)
    args = parser.parse_args()

    engine = VisionEngine(model_dir=BACKEND_DIR / "models")
    engine.load()
    print("Loaded models:", engine.loaded_models)
    print("Providers:", engine.providers)

    if not engine.is_loaded:
        print(
            "NOTE: One or both .onnx files are missing in backend/models/. "
            "Run scripts/download_models.py and scripts/export_yolo11n.py first."
        )
        return 0

    if args.image is not None:
        img = Image.open(args.image)
    else:
        img = Image.new("RGB", (640, 480), color=(114, 114, 114))

    result = engine.detect(img, mode=args.mode, confidence=args.confidence, iou=args.iou)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
