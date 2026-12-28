import type { Detection, DetectionKind } from "../types/detection";
import { nmsPerClass } from "./nms";
import { type LetterboxMeta, unletterboxToNormalized } from "./preprocess";

function buildDetections(
  boxes: Float32Array,
  scores: Float32Array,
  classIds: Int32Array,
  kept: number[],
  meta: LetterboxMeta,
  labels: string[],
  kind: DetectionKind
): Detection[] {
  const results: Detection[] = [];
  for (let r = 0; r < kept.length; r++) {
    const i = kept[r];
    const clsId = classIds[i];
    const label = labels[clsId] ?? `class_${clsId}`;
    if (kind === "gesture" && label === "no_gesture") continue;
    const bbox = unletterboxToNormalized(
      boxes[i * 4 + 0],
      boxes[i * 4 + 1],
      boxes[i * 4 + 2],
      boxes[i * 4 + 3],
      meta
    );
    if (bbox.width <= 0 || bbox.height <= 0) continue;
    results.push({
      id: `${kind}-${clsId}-${r}`,
      kind,
      label,
      classId: clsId,
      confidence: Math.round(scores[i] * 10000) / 10000,
      bbox,
    });
  }
  results.sort((a, b) => b.confidence - a.confidence);
  return results;
}

export function decodeYolo11(
  data: Float32Array,
  dims: readonly number[],
  meta: LetterboxMeta,
  labels: string[],
  confThreshold = 0.45,
  iouThreshold = 0.45
): Detection[] {
  const d1 = dims.length === 3 ? dims[1] : dims[0];
  const d2 = dims.length === 3 ? dims[2] : dims[1];
  const numAttrs = 4 + labels.length;

  // Determine whether layout is (4+C, N) or (N, 4+C)
  const attrFirst = d1 === numAttrs && d2 !== numAttrs ? true : d2 === numAttrs ? false : d1 < d2;
  const numAnchors = attrFirst ? d2 : d1;
  const stride = attrFirst ? d2 : d1;
  const attrs = attrFirst ? d1 : d2;
  const numClasses = attrs - 4;

  const boxList: number[] = [];
  const scoreList: number[] = [];
  const classList: number[] = [];

  for (let a = 0; a < numAnchors; a++) {
    let bestCls = 0;
    let bestScore = -1;
    for (let c = 0; c < numClasses; c++) {
      const s = attrFirst ? data[(4 + c) * stride + a] : data[a * attrs + 4 + c];
      if (s > bestScore) {
        bestScore = s;
        bestCls = c;
      }
    }
    if (bestScore < confThreshold) continue;

    const cx = attrFirst ? data[0 * stride + a] : data[a * attrs + 0];
    const cy = attrFirst ? data[1 * stride + a] : data[a * attrs + 1];
    const w = attrFirst ? data[2 * stride + a] : data[a * attrs + 2];
    const h = attrFirst ? data[3 * stride + a] : data[a * attrs + 3];

    boxList.push(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2);
    scoreList.push(bestScore);
    classList.push(bestCls);
  }

  const boxes = Float32Array.from(boxList);
  const scores = Float32Array.from(scoreList);
  const classIds = Int32Array.from(classList);
  const kept = nmsPerClass(boxes, scores, classIds, iouThreshold);
  return buildDetections(boxes, scores, classIds, kept, meta, labels, "object");
}

interface YoloxGridCache {
  gridX: Float32Array;
  gridY: Float32Array;
  strides: Float32Array;
  totalAnchors: number;
}

const gridCache = new Map<number, YoloxGridCache>();

function getYoloxGrid(targetSize: number): YoloxGridCache {
  const existing = gridCache.get(targetSize);
  if (existing) return existing;

  const strideList = [8, 16, 32];
  let total = 0;
  for (const s of strideList) {
    const dim = Math.floor(targetSize / s);
    total += dim * dim;
  }
  const gridX = new Float32Array(total);
  const gridY = new Float32Array(total);
  const strides = new Float32Array(total);
  let cursor = 0;
  for (const s of strideList) {
    const dim = Math.floor(targetSize / s);
    for (let y = 0; y < dim; y++) {
      for (let x = 0; x < dim; x++) {
        gridX[cursor] = x;
        gridY[cursor] = y;
        strides[cursor] = s;
        cursor++;
      }
    }
  }
  const cache = { gridX, gridY, strides, totalAnchors: total };
  gridCache.set(targetSize, cache);
  return cache;
}

function inferIsDecoded(
  data: Float32Array,
  numAnchors: number,
  attrs: number,
  expectedAnchors: number
): boolean {
  if (numAnchors !== expectedAnchors) return true;
  let maxCoord = 0;
  for (let a = 0; a < numAnchors; a++) {
    const base = a * attrs;
    for (let k = 0; k < 4; k++) {
      const val = Math.abs(data[base + k]);
      if (val > maxCoord) maxCoord = val;
    }
  }
  return maxCoord > 16.0;
}

export function decodeYolox(
  data: Float32Array,
  dims: readonly number[],
  meta: LetterboxMeta,
  labels: string[],
  confThreshold = 0.45,
  iouThreshold = 0.45,
  decoded?: boolean
): Detection[] {
  const numAnchors = dims.length === 3 ? dims[1] : dims[0];
  const attrs = dims.length === 3 ? dims[2] : dims[1];
  const numClasses = attrs - 5;
  if (numAnchors <= 0 || numClasses <= 0) return [];

  const grid = getYoloxGrid(meta.targetSize);
  const isDecoded =
    decoded !== undefined
      ? decoded
      : inferIsDecoded(data, numAnchors, attrs, grid.totalAnchors);

  const boxList: number[] = [];
  const scoreList: number[] = [];
  const classList: number[] = [];

  for (let a = 0; a < numAnchors; a++) {
    const base = a * attrs;
    const obj = data[base + 4];
    if (obj < confThreshold) continue;

    let bestCls = 0;
    let bestProb = -1;
    for (let c = 0; c < numClasses; c++) {
      const p = data[base + 5 + c];
      if (p > bestProb) {
        bestProb = p;
        bestCls = c;
      }
    }

    const score = obj * bestProb;
    if (score < confThreshold) continue;

    let cx = data[base + 0];
    let cy = data[base + 1];
    let w = data[base + 2];
    let h = data[base + 3];

    if (!isDecoded) {
      const s = grid.strides[a];
      cx = (cx + grid.gridX[a]) * s;
      cy = (cy + grid.gridY[a]) * s;
      w = Math.exp(Math.max(-10, Math.min(10, w))) * s;
      h = Math.exp(Math.max(-10, Math.min(10, h))) * s;
    }

    boxList.push(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2);
    scoreList.push(score);
    classList.push(bestCls);
  }

  const boxes = Float32Array.from(boxList);
  const scores = Float32Array.from(scoreList);
  const classIds = Int32Array.from(classList);
  const kept = nmsPerClass(boxes, scores, classIds, iouThreshold);
  return buildDetections(boxes, scores, classIds, kept, meta, labels, "gesture");
}
