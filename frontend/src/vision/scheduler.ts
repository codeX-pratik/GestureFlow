import type { Detection, DetectionKind, DetectionMode } from "../types/detection";

/**
 * Alternates object and gesture inference ticks on single-threaded WASM fallback
 * in "both" mode so mobile browsers remain responsive while briefly retaining
 * the other model's previous detections.
 */
export class InferenceScheduler {
  private turn: DetectionKind = "object";
  private lastObject: { detections: Detection[]; at: number } | null = null;
  private lastGesture: { detections: Detection[]; at: number } | null = null;
  private readonly maxHoldMs: number;

  constructor(maxHoldMs = 450) {
    this.maxHoldMs = maxHoldMs;
  }

  nextTasks(mode: DetectionMode, interleave: boolean): DetectionKind[] {
    if (mode === "object") return ["object"];
    if (mode === "gesture") return ["gesture"];
    if (!interleave) return ["object", "gesture"];

    const current = this.turn;
    this.turn = current === "object" ? "gesture" : "object";
    return [current];
  }

  record(kind: DetectionKind, detections: Detection[], nowMs = performance.now()): void {
    if (kind === "object") {
      this.lastObject = { detections, at: nowMs };
    } else {
      this.lastGesture = { detections, at: nowMs };
    }
  }

  merged(nowMs = performance.now(), mode: DetectionMode = "both"): Detection[] {
    const out: Detection[] = [];
    if (mode !== "gesture" && this.lastObject && nowMs - this.lastObject.at <= this.maxHoldMs) {
      out.push(...this.lastObject.detections);
    }
    if (mode !== "object" && this.lastGesture && nowMs - this.lastGesture.at <= this.maxHoldMs) {
      out.push(...this.lastGesture.detections);
    }
    out.sort((a, b) => b.confidence - a.confidence);
    return out;
  }

  reset(): void {
    this.lastObject = null;
    this.lastGesture = null;
    this.turn = "object";
  }
}
