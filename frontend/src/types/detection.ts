export type DetectionKind = "object" | "gesture";
export type DetectionMode = "both" | "gesture" | "object";
export type InferenceEngine = "device" | "server";
export type InputMode = "camera" | "photo";

export interface BoundingBox {
  /** Normalized to [0, 1] relative to the original frame/image width and height. */
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface Detection {
  id: string;
  kind: DetectionKind;
  label: string;
  classId: number;
  confidence: number;
  bbox: BoundingBox;
}

export interface DetectionResponse {
  mode: DetectionMode;
  engine: InferenceEngine;
  image: { width: number; height: number };
  inferenceMs: {
    gesture: number | null;
    object: number | null;
    total: number;
  };
  detections: Detection[];
}

export interface HealthResponse {
  status: "ok";
  modelsLoaded: boolean;
  runtime: "onnxruntime";
  providers: string[];
  models: {
    object: boolean;
    gesture: boolean;
  };
}

export interface ModelMeta {
  name: string;
  filename: string;
  task: DetectionKind;
  inputSize: number;
  classCount: number;
  labels: string[];
  loaded: boolean;
}

export interface ModelsResponse {
  object: ModelMeta;
  gesture: ModelMeta;
}

export interface OnDeviceLoadProgress {
  stage: "idle" | "wasm" | "object" | "gesture" | "ready" | "error";
  label: string;
  percent: number;
  provider?: string;
  error?: string;
}
