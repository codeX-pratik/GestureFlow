"""Download pretrained ONNX models into backend/models/ (single source of truth).

Usage:
    python scripts/download_models.py
    python scripts/download_models.py --yolo-url https://github.com/<user>/<repo>/releases/download/models-v1/yolo11n.onnx
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
BACKEND_MODELS_DIR = BACKEND_DIR / "models"

YOLO_ONNX_FILENAME = "yolo11n.onnx"
HAGRID_ONNX_FILENAME = "yolox_tiny_hagrid_fixed384.onnx"
HAGRID_COLORMAP_URL = (
    "https://huggingface.co/cj-mills/yolox-hagrid-onnx/resolve/main/"
    "hagrid-sample-30k-384p-colormap.json"
)
DEFAULT_HAGRID_ONNX_URL = (
    "https://huggingface.co/mimikHF/yolox-tiny-hagrid-gesture-fixed384-onnx/resolve/main/"
    "hagrid-sample-30k-384p-yolox_tiny_fixed384.onnx"
)
DEFAULT_HAGRID_SHA256 = "014df67964dcb527ea03ad5c73db6dd66da0ef3e153b13fb066e730bf0d7e465"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_file(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = destination.with_suffix(destination.suffix + ".part")
    print(f"Downloading {url} -> {destination}")
    req = urllib.request.Request(url, headers={"User-Agent": "GestureFlow/1.0"})
    with urllib.request.urlopen(req, timeout=120) as response, tmp_path.open("wb") as out:
        total = response.headers.get("Content-Length")
        total_bytes = int(total) if total and total.isdigit() else None
        downloaded = 0
        while True:
            chunk = response.read(1024 * 256)
            if not chunk:
                break
            out.write(chunk)
            downloaded += len(chunk)
            if total_bytes:
                pct = downloaded * 100.0 / total_bytes
                print(
                    f"\r  {downloaded / (1024 * 1024):.1f} / {total_bytes / (1024 * 1024):.1f} MB ({pct:.0f}%)",
                    end="",
                )
        print()
    tmp_path.replace(destination)


def provision_model(filename: str, url: str, skip_existing: bool, expected_sha256: str = "") -> bool:
    destination = BACKEND_MODELS_DIR / filename
    if skip_existing and destination.exists():
        print(f"Skipping existing {destination}")
    else:
        download_file(url, destination)
    digest = sha256_file(destination)
    print(f"SHA-256 ({filename}): {digest}")
    if expected_sha256 and digest.lower() != expected_sha256.lower():
        print(f"ERROR: SHA-256 mismatch for {filename}!", file=sys.stderr)
        return False
    return True


def verify_hagrid_colormap(url: str) -> None:
    """Compare backend/models/hagrid18.json order against the upstream colormap JSON."""
    label_path = BACKEND_MODELS_DIR / "hagrid18.json"
    if not label_path.exists():
        return
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "GestureFlow/1.0"})
        with urllib.request.urlopen(req, timeout=30) as response:
            colormap = json.loads(response.read().decode("utf-8"))
        items = colormap.get("items") if isinstance(colormap, dict) else colormap
        if not isinstance(items, list):
            return
        upstream_labels = [item.get("label") or item.get("name") for item in items if isinstance(item, dict)]
        local_labels = json.loads(label_path.read_text(encoding="utf-8"))
        if len(upstream_labels) != 19 or not all(isinstance(item, str) for item in upstream_labels):
            print(f"WARNING: unexpected upstream HaGRID colormap schema (len={len(upstream_labels)}).")
            return
        if upstream_labels != local_labels:
            print("WARNING: upstream HaGRID colormap order differs from backend/models/hagrid18.json!")
            print(f"  Upstream: {upstream_labels}")
            print(f"  Local:    {local_labels}")
    except Exception as exc:  # pragma: no cover
        print(f"Note: could not verify upstream HaGRID colormap ({exc}).")


def main() -> int:
    parser = argparse.ArgumentParser(description="Download GestureFlow ONNX models into backend/models/.")
    parser.add_argument("--hagrid-url", default=DEFAULT_HAGRID_ONNX_URL)
    parser.add_argument("--hagrid-sha256", default=DEFAULT_HAGRID_SHA256)
    parser.add_argument("--yolo-url", default="", help="Optional URL to download pre-exported yolo11n.onnx.")
    parser.add_argument("--yolo-sha256", default="", help="Optional SHA-256 checksum for yolo11n.onnx.")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--skip-colormap-check", action="store_true")
    args = parser.parse_args()

    ok = provision_model(
        HAGRID_ONNX_FILENAME,
        args.hagrid_url,
        skip_existing=args.skip_existing,
        expected_sha256=args.hagrid_sha256,
    )
    if not ok:
        return 1

    if args.yolo_url:
        ok = provision_model(
            YOLO_ONNX_FILENAME,
            args.yolo_url,
            skip_existing=args.skip_existing,
            expected_sha256=args.yolo_sha256,
        )
        if not ok:
            return 1
    else:
        print("\nNote: Pass --yolo-url <url> or run `python scripts/export_yolo11n.py` to generate yolo11n.onnx.")

    if not args.skip_colormap_check:
        verify_hagrid_colormap(HAGRID_COLORMAP_URL)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
