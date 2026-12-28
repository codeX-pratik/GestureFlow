import type { BoundingBox } from "../types/detection";

export interface LetterboxMeta {
  origW: number;
  origH: number;
  newW: number;
  newH: number;
  scale: number;
  padX: number;
  padY: number;
  targetSize: number;
}

export function computeLetterboxMeta(
  origW: number,
  origH: number,
  targetSize: number,
  centerPad: boolean
): LetterboxMeta {
  const scale = Math.min(targetSize / origW, targetSize / origH);
  const newW = Math.max(1, Math.round(origW * scale));
  const newH = Math.max(1, Math.round(origH * scale));
  const padX = centerPad ? Math.floor((targetSize - newW) / 2) : 0;
  const padY = centerPad ? Math.floor((targetSize - newH) / 2) : 0;
  return { origW, origH, newW, newH, scale, padX, padY, targetSize };
}

export function packRgbaToNchw(
  rgba: Uint8ClampedArray,
  targetSize: number,
  normalize: boolean,
  outBuffer?: Float32Array
): Float32Array {
  const planeSize = targetSize * targetSize;
  const required = 3 * planeSize;
  const tensor = outBuffer && outBuffer.length === required ? outBuffer : new Float32Array(required);
  const inv = normalize ? 1.0 / 255.0 : 1.0;

  for (let i = 0; i < planeSize; i++) {
    const p = i * 4;
    tensor[i] = rgba[p] * inv;
    tensor[planeSize + i] = rgba[p + 1] * inv;
    tensor[2 * planeSize + i] = rgba[p + 2] * inv;
  }
  return tensor;
}

export function preprocessSource(
  source: HTMLVideoElement | HTMLImageElement | HTMLCanvasElement | ImageBitmap,
  origW: number,
  origH: number,
  scratchCanvas: HTMLCanvasElement,
  targetSize: number,
  normalize: boolean,
  centerPad: boolean,
  padValue = 114,
  outBuffer?: Float32Array
): { tensor: Float32Array; meta: LetterboxMeta } {
  const meta = computeLetterboxMeta(origW, origH, targetSize, centerPad);
  if (scratchCanvas.width !== targetSize || scratchCanvas.height !== targetSize) {
    scratchCanvas.width = targetSize;
    scratchCanvas.height = targetSize;
  }
  const ctx = scratchCanvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) {
    throw new Error("Unable to acquire 2D canvas context for preprocessing.");
  }

  ctx.fillStyle = `rgb(${padValue}, ${padValue}, ${padValue})`;
  ctx.fillRect(0, 0, targetSize, targetSize);
  ctx.drawImage(source, 0, 0, origW, origH, meta.padX, meta.padY, meta.newW, meta.newH);

  const imageData = ctx.getImageData(0, 0, targetSize, targetSize);
  const tensor = packRgbaToNchw(imageData.data, targetSize, normalize, outBuffer);
  return { tensor, meta };
}

function clamp(value: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, value));
}

function round5(value: number): number {
  return Math.round(value * 100000) / 100000;
}

export function unletterboxToNormalized(
  x1: number,
  y1: number,
  x2: number,
  y2: number,
  meta: LetterboxMeta
): BoundingBox {
  const ox1 = clamp((x1 - meta.padX) / meta.scale, 0, meta.origW);
  const oy1 = clamp((y1 - meta.padY) / meta.scale, 0, meta.origH);
  const ox2 = clamp((x2 - meta.padX) / meta.scale, 0, meta.origW);
  const oy2 = clamp((y2 - meta.padY) / meta.scale, 0, meta.origH);

  const width = Math.max(0, ox2 - ox1);
  const height = Math.max(0, oy2 - oy1);

  return {
    x: round5(ox1 / meta.origW),
    y: round5(oy1 / meta.origH),
    width: round5(width / meta.origW),
    height: round5(height / meta.origH),
  };
}
