import type { BoundingBox } from "../types/detection";

export interface Rect {
  x: number;
  y: number;
  width: number;
  height: number;
}

/**
 * Computes the rendered image/video rectangle inside a container using `object-fit`.
 */
export function computeRenderedMediaRect(
  containerW: number,
  containerH: number,
  mediaW: number,
  mediaH: number,
  fit: "contain" | "cover" = "contain"
): Rect {
  if (containerW <= 0 || containerH <= 0 || mediaW <= 0 || mediaH <= 0) {
    return { x: 0, y: 0, width: 0, height: 0 };
  }

  const scale =
    fit === "cover"
      ? Math.max(containerW / mediaW, containerH / mediaH)
      : Math.min(containerW / mediaW, containerH / mediaH);

  const width = mediaW * scale;
  const height = mediaH * scale;
  const x = (containerW - width) / 2;
  const y = (containerH - height) / 2;

  return { x, y, width, height };
}

/**
 * Projects a normalized [0, 1] bounding box into canvas pixel space aligned with
 * the rendered media rect. When `mirrored` is true (front-facing selfie camera),
 * X coordinates flip without flipping label text pixels.
 */
export function projectNormalizedBox(
  bbox: BoundingBox,
  mediaRect: Rect,
  mirrored: boolean
): Rect {
  const normX = mirrored ? 1 - (bbox.x + bbox.width) : bbox.x;
  return {
    x: mediaRect.x + normX * mediaRect.width,
    y: mediaRect.y + bbox.y * mediaRect.height,
    width: Math.max(0, bbox.width * mediaRect.width),
    height: Math.max(0, bbox.height * mediaRect.height),
  };
}
