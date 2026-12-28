import { describe, expect, it } from "vitest";
import { decodeYolo11, decodeYolox } from "./decoders";
import { inferSquareInputSize } from "./engine";
import { nmsPerClass } from "./nms";
import { computeLetterboxMeta, packRgbaToNchw, unletterboxToNormalized } from "./preprocess";
import { InferenceScheduler } from "./scheduler";
import type { Detection } from "../types/detection";

describe("preprocess", () => {
  it("packs RGBA pixels to distinct [0,1] (YOLO11) and [0,255] (YOLOX) float32 NCHW ranges", () => {
    const size = 4;
    const rgba = new Uint8ClampedArray(size * size * 4);
    for (let i = 0; i < size * size; i++) {
      rgba[i * 4 + 0] = 200; // R
      rgba[i * 4 + 1] = 100; // G
      rgba[i * 4 + 2] = 50;  // B
      rgba[i * 4 + 3] = 255; // A
    }

    const yolo = packRgbaToNchw(rgba, size, true);
    const yolox = packRgbaToNchw(rgba, size, false);

    expect(yolo.length).toBe(3 * size * size);
    expect(yolo[0]).toBeCloseTo(200 / 255, 4);
    expect(yolo[size * size]).toBeCloseTo(100 / 255, 4);
    expect(yolo[2 * size * size]).toBeCloseTo(50 / 255, 4);

    expect(yolox[0]).toBeCloseTo(200, 4);
    expect(yolox[size * size]).toBeCloseTo(100, 4);
    expect(yolox[2 * size * size]).toBeCloseTo(50, 4);
  });

  it("computes portrait letterbox meta and un-letterboxes accurately for center and top-left padding", () => {
    const center = computeLetterboxMeta(300, 600, 416, true);
    expect(center.padX).toBeGreaterThan(0);
    expect(center.padY).toBe(0);

    const boxCenter = unletterboxToNormalized(
      center.padX,
      0,
      center.padX + center.newW,
      center.newH,
      center
    );
    expect(boxCenter.x).toBeCloseTo(0, 3);
    expect(boxCenter.y).toBeCloseTo(0, 3);
    expect(boxCenter.width).toBeCloseTo(1, 3);
    expect(boxCenter.height).toBeCloseTo(1, 3);

    const tl = computeLetterboxMeta(300, 600, 384, false);
    expect(tl.padX).toBe(0);
    expect(tl.padY).toBe(0);

    const boxHalf = unletterboxToNormalized(0, 0, tl.newW / 2, tl.newH / 2, tl);
    expect(boxHalf.width).toBeCloseTo(0.5, 3);
    expect(boxHalf.height).toBeCloseTo(0.5, 3);
  });
});

describe("nmsPerClass", () => {
  it("suppresses lower-score overlaps only within the same class", () => {
    const boxes = new Float32Array([
      10, 10, 100, 100,
      12, 12, 98, 98,
      10, 10, 100, 100,
    ]);
    const scores = new Float32Array([0.9, 0.7, 0.85]);
    const classIds = new Int32Array([1, 1, 2]);
    expect(nmsPerClass(boxes, scores, classIds, 0.45)).toEqual([0, 2]);
  });
});

describe("decoders", () => {
  it("decodes synthetic YOLO11 (1, 7, 3) output matching backend parity", () => {
    const labels = ["person", "cup", "cell phone"];
    const data = new Float32Array(7 * 3);
    // [attr, anchor] layout (1, 4+3, 3)
    const set = (attr: number, anchor: number, value: number) => {
      data[attr * 3 + anchor] = value;
    };
    set(0, 0, 208); set(1, 0, 208); set(2, 0, 100); set(3, 0, 100); set(5, 0, 0.88);
    set(0, 1, 104); set(1, 1, 104); set(2, 1, 80);  set(3, 1, 120); set(4, 1, 0.94);
    set(0, 2, 300); set(1, 2, 300); set(2, 2, 50);  set(3, 2, 50);  set(6, 2, 0.2);

    const meta = computeLetterboxMeta(416, 416, 416, true);
    const dets = decodeYolo11(data, [1, 7, 3], meta, labels, 0.45, 0.45);
    expect(dets).toHaveLength(2);
    expect(dets[0].label).toBe("person");
    expect(dets[0].kind).toBe("object");
    expect(dets[0].confidence).toBeCloseTo(0.94, 3);
    expect(dets[1].label).toBe("cup");
    expect(dets[1].bbox.x).toBeCloseTo(158 / 416, 3);
    expect(dets[1].bbox.width).toBeCloseTo(100 / 416, 3);
  });

  it("decodes YOLOX pre-decoded and raw stride-grid outputs (and skips no_gesture)", () => {
    const labels = Array.from({ length: 19 }, (_, i) =>
      i === 4 ? "like" : i === 6 ? "no_gesture" : `g${i}`
    );
    const meta = computeLetterboxMeta(384, 384, 384, false);

    // Pre-decoded (1, 2, 24)
    const pre = new Float32Array(2 * 24);
    pre[0] = 192; pre[1] = 192; pre[2] = 96; pre[3] = 96; pre[4] = 0.95; pre[5 + 4] = 0.9;
    pre[24 + 0] = 50; pre[24 + 1] = 50; pre[24 + 2] = 40; pre[24 + 3] = 40; pre[24 + 4] = 0.5; pre[24 + 5 + 4] = 0.5;
    const preDets = decodeYolox(pre, [1, 2, 24], meta, labels, 0.45, 0.45, true);
    expect(preDets).toHaveLength(1);
    expect(preDets[0].label).toBe("like");
    expect(preDets[0].kind).toBe("gesture");
    expect(preDets[0].confidence).toBeCloseTo(0.95 * 0.9, 3);
    expect(preDets[0].bbox.x).toBeCloseTo(144 / 384, 3);

    // Raw grid (1, 3024, 24)
    const raw = new Float32Array(3024 * 24);
    const idx = 10 * 48 + 10;
    raw[idx * 24 + 0] = 0.5;
    raw[idx * 24 + 1] = 0.5;
    raw[idx * 24 + 2] = Math.log(8);
    raw[idx * 24 + 3] = Math.log(8);
    raw[idx * 24 + 4] = 0.9;
    raw[idx * 24 + 5 + 4] = 0.85;
    const rawDets = decodeYolox(raw, [1, 3024, 24], meta, labels, 0.45, 0.45, false);
    expect(rawDets).toHaveLength(1);
    expect(rawDets[0].label).toBe("like");
    expect(rawDets[0].bbox.width).toBeCloseTo(64 / 384, 3);

    // Verify no_gesture is filtered out
    const ng = new Float32Array(24);
    ng[0] = 192; ng[1] = 192; ng[2] = 96; ng[3] = 96; ng[4] = 0.99; ng[5 + 6] = 0.99;
    expect(decodeYolox(ng, [1, 1, 24], meta, labels, 0.45, 0.45, true)).toEqual([]);
  });
});

describe("InferenceScheduler", () => {
  const sampleObj: Detection = {
    id: "o1",
    kind: "object",
    label: "cup",
    classId: 41,
    confidence: 0.88,
    bbox: { x: 0.1, y: 0.1, width: 0.2, height: 0.2 },
  };
  const sampleGest: Detection = {
    id: "g1",
    kind: "gesture",
    label: "like",
    classId: 4,
    confidence: 0.92,
    bbox: { x: 0.4, y: 0.4, width: 0.2, height: 0.2 },
  };

  it("interleaves object and gesture ticks on WASM fallback and expires stale detections", () => {
    const scheduler = new InferenceScheduler(450);

    expect(scheduler.nextTasks("both", true)).toEqual(["object"]);
    scheduler.record("object", [sampleObj], 100);
    expect(scheduler.merged(120, "both").map((d) => d.label)).toEqual(["cup"]);

    expect(scheduler.nextTasks("both", true)).toEqual(["gesture"]);
    scheduler.record("gesture", [sampleGest], 200);
    // Both visible because object is within 450ms hold window
    expect(scheduler.merged(300, "both").map((d) => d.label)).toEqual(["like", "cup"]);

    // After 450ms without object update, only fresh gesture remains
    expect(scheduler.merged(600, "both").map((d) => d.label)).toEqual(["like"]);

    // On WebGPU (non-interleaved), runs both simultaneously
    expect(scheduler.nextTasks("both", false)).toEqual(["object", "gesture"]);
    expect(scheduler.nextTasks("gesture", true)).toEqual(["gesture"]);
  });
});

describe("inferSquareInputSize", () => {
  it("reads tensor shape from onnxruntime-web ValueMetadata[] array", () => {
    const fakeSession = {
      inputMetadata: [{ name: "images", isTensor: true, shape: [1, 3, 640, 640], type: "float32" }],
    } as unknown as Parameters<typeof inferSquareInputSize>[0];
    expect(inferSquareInputSize(fakeSession, 416)).toBe(640);

    const dynamicSession = {
      inputMetadata: [{ name: "images", isTensor: true, shape: [1, 3, "h", "w"], type: "float32" }],
    } as unknown as Parameters<typeof inferSquareInputSize>[0];
    expect(inferSquareInputSize(dynamicSession, 416)).toBe(416);
  });
});
