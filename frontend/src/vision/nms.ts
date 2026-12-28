/**
 * Per-class Non-Maximum Suppression (NMS).
 * `boxes` is a flat Float32Array of length N * 4 containing `[x1, y1, x2, y2]`.
 */
export function nmsPerClass(
  boxes: Float32Array,
  scores: Float32Array,
  classIds: Int32Array,
  iouThreshold = 0.45
): number[] {
  const count = scores.length;
  if (count === 0) return [];

  const groups = new Map<number, number[]>();
  for (let i = 0; i < count; i++) {
    const cls = classIds[i];
    const bucket = groups.get(cls);
    if (bucket) {
      bucket.push(i);
    } else {
      groups.set(cls, [i]);
    }
  }

  const kept: number[] = [];

  for (const indices of groups.values()) {
    indices.sort((a, b) => scores[b] - scores[a]);
    const suppressed = new Uint8Array(indices.length);

    for (let i = 0; i < indices.length; i++) {
      if (suppressed[i]) continue;
      const idxA = indices[i];
      kept.push(idxA);

      const ax1 = boxes[idxA * 4 + 0];
      const ay1 = boxes[idxA * 4 + 1];
      const ax2 = boxes[idxA * 4 + 2];
      const ay2 = boxes[idxA * 4 + 3];
      const areaA = Math.max(0, ax2 - ax1) * Math.max(0, ay2 - ay1);

      for (let j = i + 1; j < indices.length; j++) {
        if (suppressed[j]) continue;
        const idxB = indices[j];

        const bx1 = boxes[idxB * 4 + 0];
        const by1 = boxes[idxB * 4 + 1];
        const bx2 = boxes[idxB * 4 + 2];
        const by2 = boxes[idxB * 4 + 3];
        const areaB = Math.max(0, bx2 - bx1) * Math.max(0, by2 - by1);

        const ix1 = Math.max(ax1, bx1);
        const iy1 = Math.max(ay1, by1);
        const ix2 = Math.min(ax2, bx2);
        const iy2 = Math.min(ay2, by2);

        const inter = Math.max(0, ix2 - ix1) * Math.max(0, iy2 - iy1);
        const union = areaA + areaB - inter;
        const iou = union > 0 ? inter / union : 0;

        if (iou > iouThreshold) {
          suppressed[j] = 1;
        }
      }
    }
  }

  kept.sort((a, b) => scores[b] - scores[a]);
  return kept;
}
