import type {
  DetectionMode,
  DetectionResponse,
  HealthResponse,
  ModelsResponse,
} from "../types/detection";

const API_BASE = (import.meta.env.VITE_API_BASE_URL ?? "").replace(/\/$/, "");

export class ServerUnavailableError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "ServerUnavailableError";
  }
}

export class ApiError extends Error {
  public readonly status: number;

  constructor(message: string, status: number) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

function buildUrl(path: string): string {
  return `${API_BASE}${path}`;
}

async function parseErrorDetail(resp: Response): Promise<string> {
  try {
    const body = (await resp.json()) as { detail?: string };
    if (typeof body.detail === "string" && body.detail.trim()) return body.detail;
  } catch {
    // ignore JSON parse failure
  }
  return `Server responded with HTTP ${resp.status}.`;
}

export async function checkHealth(signal?: AbortSignal, timeoutMs = 8000): Promise<HealthResponse> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  const onAbort = () => controller.abort();
  signal?.addEventListener("abort", onAbort, { once: true });

  try {
    const resp = await fetch(buildUrl("/api/health"), {
      method: "GET",
      signal: controller.signal,
    });
    if (!resp.ok) {
      throw new ServerUnavailableError(await parseErrorDetail(resp));
    }
    return (await resp.json()) as HealthResponse;
  } catch (err) {
    if (err instanceof ServerUnavailableError) throw err;
    if (err instanceof DOMException && err.name === "AbortError") {
      throw new ServerUnavailableError("Backend timed out or is waking up.");
    }
    throw new ServerUnavailableError("Cannot reach Python backend.");
  } finally {
    clearTimeout(timer);
    signal?.removeEventListener("abort", onAbort);
  }
}

export async function fetchModels(): Promise<ModelsResponse> {
  const resp = await fetch(buildUrl("/api/models"));
  if (!resp.ok) {
    throw new ApiError(await parseErrorDetail(resp), resp.status);
  }
  return (await resp.json()) as ModelsResponse;
}

export async function detectImage(
  blob: Blob,
  mode: DetectionMode,
  confidence: number,
  iou = 0.45,
  signal?: AbortSignal,
  timeoutMs = 30000
): Promise<DetectionResponse> {
  const form = new FormData();
  const ext = blob.type === "image/png" ? "png" : blob.type === "image/webp" ? "webp" : "jpg";
  form.append("file", blob, `frame.${ext}`);
  form.append("mode", mode);
  form.append("confidence", String(confidence));
  form.append("iou", String(iou));

  const controller = new AbortController();
  let timedOut = false;
  const timer = setTimeout(() => {
    timedOut = true;
    controller.abort();
  }, timeoutMs);
  const onAbort = () => controller.abort();
  signal?.addEventListener("abort", onAbort, { once: true });

  let resp: Response;
  try {
    resp = await fetch(buildUrl("/api/detect"), {
      method: "POST",
      body: form,
      signal: controller.signal,
    });
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") {
      if (timedOut) {
        throw new ServerUnavailableError("Python backend timed out (it may be waking up).");
      }
      throw err;
    }
    throw new ServerUnavailableError("Python backend is unreachable or waking up.");
  } finally {
    clearTimeout(timer);
    signal?.removeEventListener("abort", onAbort);
  }

  if (!resp.ok) {
    const detail = await parseErrorDetail(resp);
    if (resp.status === 502 || resp.status === 503 || resp.status === 504) {
      throw new ServerUnavailableError(detail);
    }
    throw new ApiError(detail, resp.status);
  }

  return (await resp.json()) as DetectionResponse;
}
