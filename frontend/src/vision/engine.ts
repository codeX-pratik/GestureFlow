import type * as OrtTypes from "onnxruntime-web";
import type {
  Detection,
  DetectionKind,
  DetectionMode,
  DetectionResponse,
  OnDeviceLoadProgress,
} from "../types/detection";
import { decodeYolo11, decodeYolox } from "./decoders";
import { DEFAULT_COCO_LABELS, DEFAULT_HAGRID_LABELS, loadLabels } from "./labels";
import { preprocessSource } from "./preprocess";

const OBJECT_MODEL_URL = "/models/yolo11n.onnx";
const GESTURE_MODEL_URL = "/models/yolox_tiny_hagrid_fixed384.onnx";

export function inferSquareInputSize(
  session: Pick<OrtTypes.InferenceSession, "inputMetadata">,
  fallback: number
): number {
  const meta = session.inputMetadata?.[0];
  if (meta && meta.isTensor && Array.isArray(meta.shape)) {
    const h = meta.shape[2];
    if (typeof h === "number" && h > 0) return h;
  }
  return fallback;
}

async function fetchModelBuffer(url: string, label: string): Promise<ArrayBuffer> {
  const resp = await fetch(url);
  if (!resp.ok) {
    throw new Error(
      `Missing ${label} (${url} returned HTTP ${resp.status}). Provision models with scripts/download_models.py and scripts/export_yolo11n.py, or switch to Server mode.`
    );
  }
  const contentType = resp.headers.get("content-type") ?? "";
  if (contentType.includes("text/html")) {
    throw new Error(
      `${label} was not found at ${url} (received HTML fallback). Run the model setup scripts to place .onnx files in frontend/public/models/.`
    );
  }
  return resp.arrayBuffer();
}

export class OnDeviceEngine {
  private ort: typeof OrtTypes | null = null;
  private objectSession: OrtTypes.InferenceSession | null = null;
  private gestureSession: OrtTypes.InferenceSession | null = null;
  private objectLabels: string[] = DEFAULT_COCO_LABELS;
  private gestureLabels: string[] = DEFAULT_HAGRID_LABELS;
  private objectInputSize = 416;
  private gestureInputSize = 384;
  private scratchObject: HTMLCanvasElement;
  private scratchGesture: HTMLCanvasElement;
  private objectTensorBuffer: Float32Array | null = null;
  private gestureTensorBuffer: Float32Array | null = null;
  private loadingPromise: Promise<void> | null = null;

  public provider: "webgpu" | "wasm" = "wasm";
  public isReady = false;

  constructor() {
    this.scratchObject = document.createElement("canvas");
    this.scratchGesture = document.createElement("canvas");
  }

  get shouldInterleave(): boolean {
    return this.provider === "wasm";
  }

  async load(onProgress?: (progress: OnDeviceLoadProgress) => void): Promise<void> {
    if (this.isReady) {
      onProgress?.({ stage: "ready", label: "Models ready", percent: 100, provider: this.provider });
      return;
    }
    if (this.loadingPromise) {
      return this.loadingPromise;
    }

    this.loadingPromise = this._loadInternal(onProgress).finally(() => {
      this.loadingPromise = null;
    });
    return this.loadingPromise;
  }

  private async _loadInternal(onProgress?: (progress: OnDeviceLoadProgress) => void): Promise<void> {
    try {
      onProgress?.({ stage: "wasm", label: "Initializing ONNX Runtime…", percent: 10 });
      const ort = await import("onnxruntime-web");
      this.ort = ort;

      // Self-hosted WASM assets copied by vite-plugin-static-copy; single-threaded avoids COOP/COEP issues.
      ort.env.wasm.wasmPaths = "/ort/";
      ort.env.wasm.numThreads = 1;
      ort.env.wasm.simd = true;

      const hasWebGpu = typeof navigator !== "undefined" && "gpu" in navigator;
      const candidateProviders: Array<"webgpu" | "wasm"> = hasWebGpu ? ["webgpu", "wasm"] : ["wasm"];

      const [objectLabels, gestureLabels, objectBytes, gestureBytes] = await Promise.all([
        loadLabels("/models/coco80.json", DEFAULT_COCO_LABELS),
        loadLabels("/models/hagrid18.json", DEFAULT_HAGRID_LABELS),
        fetchModelBuffer(OBJECT_MODEL_URL, "YOLO11n model"),
        fetchModelBuffer(GESTURE_MODEL_URL, "HaGRID YOLOX-Tiny model"),
      ]);
      this.objectLabels = objectLabels;
      this.gestureLabels = gestureLabels;

      onProgress?.({ stage: "object", label: "Initializing detection…", percent: 55 });
      const objectLoaded = await this.createSessionWithFallback(ort, objectBytes, candidateProviders);
      this.objectSession = objectLoaded.session;
      this.provider = objectLoaded.provider;
      this.objectInputSize = inferSquareInputSize(this.objectSession, 416);

      onProgress?.({ stage: "gesture", label: "Almost ready…", percent: 82 });
      const gestureLoaded = await this.createSessionWithFallback(
        ort,
        gestureBytes,
        [this.provider, "wasm"].filter((p, i, arr) => arr.indexOf(p) === i) as Array<"webgpu" | "wasm">
      );
      this.gestureSession = gestureLoaded.session;
      this.gestureInputSize = inferSquareInputSize(this.gestureSession, 384);

      this.objectTensorBuffer = new Float32Array(3 * this.objectInputSize * this.objectInputSize);
      this.gestureTensorBuffer = new Float32Array(3 * this.gestureInputSize * this.gestureInputSize);

      console.info(
        `[GestureFlow] ONNX Runtime ready (provider=${this.provider}, object=${this.objectInputSize}px, gesture=${this.gestureInputSize}px)`
      );

      this.isReady = true;
      onProgress?.({ stage: "ready", label: "Models ready", percent: 100, provider: this.provider });
    } catch (err) {
      const message = err instanceof Error ? err.message : "Failed to initialize on-device models.";
      onProgress?.({ stage: "error", label: "On-device model load failed", percent: 0, error: message });
      throw err;
    }
  }

  private async createSessionWithFallback(
    ort: typeof OrtTypes,
    bytes: ArrayBuffer,
    providers: Array<"webgpu" | "wasm">
  ): Promise<{ session: OrtTypes.InferenceSession; provider: "webgpu" | "wasm" }> {
    let lastError: unknown = null;
    for (const provider of providers) {
      try {
        const session = await ort.InferenceSession.create(bytes, {
          executionProviders: [provider],
          graphOptimizationLevel: "all",
        });
        return { session, provider };
      } catch (err) {
        lastError = err;
      }
    }
    throw lastError instanceof Error ? lastError : new Error("Failed to create ONNX Runtime session.");
  }

  async runTask(
    kind: DetectionKind,
    source: HTMLVideoElement | HTMLImageElement | HTMLCanvasElement | ImageBitmap,
    origW: number,
    origH: number,
    confidence: number,
    iou = 0.45
  ): Promise<{ detections: Detection[]; ms: number }> {
    if (!this.ort) throw new Error("ONNX Runtime is not initialized.");

    const t0 = performance.now();
    if (kind === "object") {
      if (!this.objectSession) throw new Error("Object model not loaded.");
      const { tensor, meta } = preprocessSource(
        source,
        origW,
        origH,
        this.scratchObject,
        this.objectInputSize,
        true,
        true,
        114,
        this.objectTensorBuffer ?? undefined
      );
      const inputTensor = new this.ort.Tensor("float32", tensor, [
        1,
        3,
        this.objectInputSize,
        this.objectInputSize,
      ]);
      const inputName = this.objectSession.inputNames[0];
      let outputs: OrtTypes.InferenceSession.OnnxValueMapType | null = null;
      try {
        outputs = await this.objectSession.run({ [inputName]: inputTensor });
        const out = outputs[this.objectSession.outputNames[0]];
        const detections = decodeYolo11(
          out.data as Float32Array,
          out.dims,
          meta,
          this.objectLabels,
          confidence,
          iou
        );
        return { detections, ms: Math.round((performance.now() - t0) * 10) / 10 };
      } finally {
        inputTensor.dispose();
        if (outputs) {
          for (const val of Object.values(outputs)) {
            if (typeof val.dispose === "function") val.dispose();
          }
        }
      }
    } else {
      if (!this.gestureSession) throw new Error("Gesture model not loaded.");
      const { tensor, meta } = preprocessSource(
        source,
        origW,
        origH,
        this.scratchGesture,
        this.gestureInputSize,
        true,
        false,
        114,
        this.gestureTensorBuffer ?? undefined
      );
      const inputTensor = new this.ort.Tensor("float32", tensor, [
        1,
        3,
        this.gestureInputSize,
        this.gestureInputSize,
      ]);
      const inputName = this.gestureSession.inputNames[0];
      let outputs: OrtTypes.InferenceSession.OnnxValueMapType | null = null;
      try {
        outputs = await this.gestureSession.run({ [inputName]: inputTensor });
        const out = outputs[this.gestureSession.outputNames[0]];
        const detections = decodeYolox(
          out.data as Float32Array,
          out.dims,
          meta,
          this.gestureLabels,
          confidence,
          iou
        );
        return { detections, ms: Math.round((performance.now() - t0) * 10) / 10 };
      } finally {
        inputTensor.dispose();
        if (outputs) {
          for (const val of Object.values(outputs)) {
            if (typeof val.dispose === "function") val.dispose();
          }
        }
      }
    }
  }

  async detect(
    source: HTMLVideoElement | HTMLImageElement | HTMLCanvasElement | ImageBitmap,
    origW: number,
    origH: number,
    mode: DetectionMode,
    confidence: number,
    iou = 0.45
  ): Promise<DetectionResponse> {
    const t0 = performance.now();
    const detections: Detection[] = [];
    let objectMs: number | null = null;
    let gestureMs: number | null = null;

    if (mode === "both" || mode === "object") {
      const res = await this.runTask("object", source, origW, origH, confidence, iou);
      detections.push(...res.detections);
      objectMs = res.ms;
    }
    if (mode === "both" || mode === "gesture") {
      const res = await this.runTask("gesture", source, origW, origH, confidence, iou);
      detections.push(...res.detections);
      gestureMs = res.ms;
    }

    detections.sort((a, b) => b.confidence - a.confidence);
    return {
      mode,
      engine: "device",
      image: { width: origW, height: origH },
      inferenceMs: {
        gesture: gestureMs,
        object: objectMs,
        total: Math.round((performance.now() - t0) * 10) / 10,
      },
      detections,
    };
  }
}
