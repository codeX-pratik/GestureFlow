import fs from "node:fs";
import path from "node:path";
import { defineConfig } from "vitest/config";
import type { Plugin } from "vite";
import react from "@vitejs/plugin-react";
import { viteStaticCopy } from "vite-plugin-static-copy";

const BACKEND_MODELS_DIR = path.resolve(__dirname, "../backend/models");

/** Serves `backend/models/*` at `/models/*` during local `vite dev` without duplicating files. */
function serveBackendModelsDev(): Plugin {
  return {
    name: "serve-backend-models-dev",
    configureServer(server) {
      server.middlewares.use("/models", (req, res, next) => {
        const reqPath = (req.url ?? "").split("?")[0].replace(/^\/+/, "");
        const safeName = path.basename(reqPath);
        if (!safeName || safeName !== reqPath) return next();
        const filePath = path.join(BACKEND_MODELS_DIR, safeName);
        if (!fs.existsSync(filePath) || !fs.statSync(filePath).isFile()) return next();
        if (safeName.endsWith(".json")) {
          res.setHeader("Content-Type", "application/json");
        } else if (safeName.endsWith(".onnx")) {
          res.setHeader("Content-Type", "application/octet-stream");
        }
        fs.createReadStream(filePath).pipe(res);
      });
    },
  };
}

export default defineConfig({
  plugins: [
    react(),
    serveBackendModelsDev(),
    viteStaticCopy({
      targets: [
        {
          src: [
            "node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.wasm",
            "node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.mjs",
            "node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.jsep.wasm",
            "node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.jsep.mjs",
          ],
          dest: "ort",
        },
        {
          src: [
            "../backend/models/*.onnx",
            "../backend/models/*.json",
          ],
          dest: "models",
        },
      ],
    }),
  ],
  optimizeDeps: {
    exclude: ["onnxruntime-web"],
  },
  server: {
    port: 5173,
    proxy: {
      "/api": {
        target: "http://127.0.0.1:8000",
        changeOrigin: true,
      },
    },
  },
  test: {
    environment: "jsdom",
    globals: true,
  },
});
