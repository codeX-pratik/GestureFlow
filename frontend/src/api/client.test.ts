import { afterEach, describe, expect, it, vi } from "vitest";
import { ApiError, ServerUnavailableError, checkHealth, detectImage } from "./client";

describe("api client", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("returns health response on 200", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      new Response(
        JSON.stringify({
          status: "ok",
          modelsLoaded: true,
          runtime: "onnxruntime",
          providers: ["CPUExecutionProvider"],
          models: { object: true, gesture: true },
        }),
        { status: 200, headers: { "Content-Type": "application/json" } }
      )
    );
    const res = await checkHealth();
    expect(res.modelsLoaded).toBe(true);
  });

  it("throws ServerUnavailableError on 503", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      new Response(JSON.stringify({ detail: "Model not loaded" }), { status: 503 })
    );
    const blob = new Blob(["fake"], { type: "image/png" });
    await expect(detectImage(blob, "both", 0.45, 0.45)).rejects.toBeInstanceOf(
      ServerUnavailableError
    );
  });

  it("throws ApiError with status code on 413 oversized payload", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      new Response(JSON.stringify({ detail: "Image exceeds maximum allowed size of 8 MB." }), {
        status: 413,
      })
    );
    const blob = new Blob(["fake"], { type: "image/png" });
    await expect(detectImage(blob, "both", 0.45, 0.45)).rejects.toMatchObject({
      status: 413,
    });
    expect(new ApiError("msg", 413).status).toBe(413);
  });

  it("throws ServerUnavailableError on network failure", async () => {
    vi.spyOn(globalThis, "fetch").mockRejectedValueOnce(new TypeError("Failed to fetch"));
    await expect(checkHealth()).rejects.toBeInstanceOf(ServerUnavailableError);
  });

  it("times out detectImage and throws ServerUnavailableError", async () => {
    vi.spyOn(globalThis, "fetch").mockImplementationOnce(
      (_input, init) =>
        new Promise((_resolve, reject) => {
          init?.signal?.addEventListener("abort", () => {
            reject(new DOMException("Aborted", "AbortError"));
          });
        })
    );
    const blob = new Blob(["fake"], { type: "image/png" });
    await expect(detectImage(blob, "both", 0.45, 0.45, undefined, 25)).rejects.toBeInstanceOf(
      ServerUnavailableError
    );
  });
});
