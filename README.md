# GestureFlow

Real-time **hand gesture recognition** (`HaGRID YOLOX-Tiny`, 18 active gestures) and **everyday object detection** (`YOLO11n`, 80 COCO objects) in one responsive web application for **PC and mobile devices** — displaying bounding boxes, labels, and live **confidence (`%`)** for every detected sign and object.

Designed as a clean, **single-project Vercel deployment** combining a **React + Vite + TypeScript** frontend and a lightweight **Python FastAPI + `onnxruntime`** backend with **zero duplicate model files**.

---

## Architecture

```mermaid
flowchart LR
  User["PC / Mobile Browser"] -->|"HTTPS /"| FE["React + Vite + TypeScript\n(frontend/)"]
  FE -->|"Loads once & caches"| Assets["/models/*.onnx + /ort/*.wasm\n(copied from backend/models/)"]
  FE -->|"On-Device Inference\n(WebGPU / WASM + 60 FPS Lerp)"| Canvas["Live Camera Canvas\nBoxes + Label · %"]

  Client["API Clients"] -->|"/api/health · /api/models · /api/detect"| Bridge["api/index.py\n(Vercel Python Function)"]
  Bridge --> BE["FastAPI + onnxruntime CPU\n(backend/app/)"]
  BE --> Models["backend/models/\nSingle Source of Truth"]
```

- **Why live camera runs on-device:** Running `onnxruntime-web` inside the browser delivers low-latency FPS on both PC and mobile, keeps video frames private on the user's device, and avoids serverless cold starts or per-frame upload lag.
- **Why `backend/models/` is the single source of truth:** `vite.config.ts` serves `backend/models/` at `/models/*` in local dev and copies them into `frontend/dist/models/` during `vite build`. `api/index.py` reuses the exact same `backend/models/` directory for `/api/*`.

---

## Features

- **Landing Page** — Clean dark-studio hero, feature cards, supported gesture showcase, and **Launch Live Camera** button.
- **Live Camera Detector:**
  - **`Both | Gesture | Object`** detection mode switcher
  - Explicit **Start / Stop Camera** prompt and controls (camera never auto-starts unexpectedly)
  - **Flip** camera (front/back on mobile and multi-camera PCs) with **upright, un-mirrored labels** on selfie feeds
  - **Pause / Resume** live detection
  - **Confidence Slider** (`15%`–`90%`, default `45%`) filtering both boxes and the active detection strip
  - **Live FPS** counter and compact sorted detection pills (`label · XX%`)
  - **60 FPS box smoothing (EMA lerp)** and pre-allocated reusable `Float32Array` tensor buffers
  - Minimal centered `Loading…` spinner with retry fallback on errors
- **Clickable `GestureFlow` Logo** — Stops the camera cleanly and returns to the landing page.
- **PWA-ready** — Includes `manifest.webmanifest`, safe-area mobile layout (`100dvh`), and touch-friendly controls.

---

## Pretrained Models

Both models are stored **once** in `backend/models/` (~29.4 MB total):

| Task | Model | Input | Preprocessing | Output / Classes | Size |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **Objects** | `yolo11n.onnx` | `416×416` RGB | Center letterbox pad `114`, scaled **`[0, 1]`** | 80 COCO classes (`(1, 84, 3549)`) | `10.15 MB` |
| **Gestures** | `yolox_tiny_hagrid_fixed384.onnx` | `384×384` RGB | Top-left letterbox pad `114`, scaled **`[0, 1]`** | 19 HaGRID classes (`(1, 3024, 24)`); `no_gesture` filtered out automatically | `19.28 MB` |

**Supported active gestures (18):** `call`, `dislike`, `fist`, `four`, `like`, `mute`, `ok`, `one`, `palm`, `peace`, `peace_inverted`, `rock`, `stop`, `stop_inverted`, `three`, `three2`, `two_up`, `two_up_inverted`.

*(Percentages displayed on boxes and pills represent each model's **confidence score** for that detection.)*

---

## Project Structure

```text
GestureFlow/
├── api/
│   └── index.py               # Vercel Python serverless entrypoint (bridges to backend/app)
├── backend/
│   ├── models/                # SINGLE source of truth: .onnx files + coco80.json + hagrid18.json
│   ├── app/
│   │   ├── main.py            # FastAPI routes, CORS, upload guards, threadpool inference
│   │   ├── config.py          # Environment settings & limits
│   │   ├── schemas.py         # Pydantic response schemas
│   │   └── vision/            # labels, Pillow/NumPy preprocess, NMS, YOLO11/YOLOX decoders, engine
│   ├── scripts/
│   │   ├── download_models.py # Downloads HaGRID YOLOX-Tiny (+ optional --yolo-url) with SHA-256 check
│   │   ├── export_yolo11n.py  # Dev-only exporter for fixed-shape yolo11n.onnx
│   │   └── check_parity.py    # CLI smoke test for Python VisionEngine output JSON
│   ├── tests/                 # pytest unit & API tests
│   └── requirements.txt       # Lightweight prod deps (no torch, ultralytics, or opencv)
├── frontend/
│   ├── public/                # favicon.svg & manifest.webmanifest only
│   ├── src/
│   │   ├── App.tsx            # View routing (landing/detector) + live camera inference loop
│   │   ├── api/               # FastAPI TypeScript client + tests
│   │   ├── components/        # LandingPage, TopBar, Viewport, ControlBar, DetectionStrip, ModelLoader
│   │   ├── hooks/             # useCamera (portrait/landscape resize-safe), useServerStatus
│   │   ├── types/             # Shared Detection / Response TypeScript interfaces
│   │   ├── utils/             # Object-fit & mirror-safe box projection + tests
│   │   └── vision/            # onnxruntime-web engine, preprocess, NMS, decoders, scheduler + tests
│   ├── package.json
│   └── vite.config.ts         # Serves & copies ../backend/models/ and ORT WASM assets
├── .gitignore
├── requirements.txt           # Points to backend/requirements.txt for Vercel Python
├── vercel.json                # Builds frontend + routes /api/* to api/index.py
└── README.md
```

---

## Backend API Endpoints

| Method | Path | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Health status, loaded models, active `onnxruntime` provider |
| `GET` | `/api/models` | Metadata, input sizes, and canonical class label arrays for both models |
| `POST` | `/api/detect` | Multipart upload (`file`, `mode=both\|gesture\|object`, `confidence`, `iou`) → normalized `[0, 1]` `DetectionResponse` JSON |

**Upload safety guards:** Validates allowed MIME types (`JPEG`, `PNG`, `WebP`), verifies actual image format header (blocks spoofed files), enforces max file size (`8 MB` default) and max pixel count (`20M` pixels), catches `DecompressionBombError`, applies EXIF orientation transpose, and executes inference in a worker threadpool.

---

## Tech Stack

- **Frontend:** React 19, TypeScript, Vite 6, `onnxruntime-web`, `lucide-react`, Vitest
- **Backend:** Python 3.11+ (FastAPI, Uvicorn, `onnxruntime`, NumPy, Pillow, Pydantic, pytest)
- **Deployment:** Single Vercel project (static Vite frontend + Python serverless API)

---

## Local Development

### Frontend
```bash
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173`. Vite automatically serves `/models/*` straight from `backend/models/` and proxies `/api/*` to `http://127.0.0.1:8000`.

### Backend (FastAPI)
```bash
pip install -r requirements.txt
uvicorn api.index:app --reload --port 8000
```
- Health check: `http://localhost:8000/api/health`
- Interactive Swagger docs: `http://localhost:8000/docs`

*(If you ever need to re-provision the models, run `python backend/scripts/download_models.py` and—in a local dev environment with `ultralytics` + `onnx`—`python backend/scripts/export_yolo11n.py --imgsz 416 --opset 17`.)*

---

## Deploy on Vercel (Frontend + Backend Together)

1. Push this repository to GitHub (`backend/models/*.onnx` are tracked, ~29.4 MB total).
2. In **Vercel**, choose **Add New → Project** and import your GitHub repository.
3. Keep **Root Directory** at the **repository root (`.`)**.
   - [vercel.json](vercel.json) runs `npm --prefix frontend install` + `npm --prefix frontend run build` → `frontend/dist`, bundles `backend/**` into `api/index.py`, routes `/api/*` to Python, and serves SPA routes + `.wasm` MIME headers.
   - [requirements.txt](requirements.txt) installs `backend/requirements.txt` for Vercel's Python runtime.
4. *(If Vercel reports a function bundle size limit)* add environment variable **`VERCEL_SUPPORT_LARGE_FUNCTIONS=1`** in Project Settings and redeploy.
5. Click **Deploy**. Vercel automatically provides **HTTPS**, enabling live camera access on Android Chrome and iOS Safari.

---

## Verification Commands

```bash
# Backend unit & API tests
PYTHONPATH=backend pytest backend/tests -v

# Python VisionEngine smoke test with real models
python backend/scripts/check_parity.py

# Frontend typecheck, tests, and production build
npm --prefix frontend run typecheck
npm --prefix frontend test -- --run
npm --prefix frontend run build
```

---

## Mobile & Performance Notes

- **HTTPS required:** Browsers restrict camera access (`getUserMedia`) to HTTPS or `localhost`.
- **Front-camera mirroring:** The selfie video mirrors naturally while bounding-box X coordinates flip mathematically so **labels stay readable left-to-right**.
- **WebGPU + WASM fallback:** Attempts WebGPU when available and falls back cleanly to single-threaded WASM (no `COOP`/`COEP` headers required) with frame interleaving in `Both` mode and 60 FPS box smoothing.
- **Tip for CPU-only devices:** Switch to **`Gesture`** or **`Object`** mode in the top bar for the highest frame rate.

---

## Licenses & Attribution

- **GestureFlow code:** Personal / open-source project.
- **`YOLO11n`:** Ultralytics YOLO11 — **AGPL-3.0** (a commercial license from Ultralytics is required for closed-source commercial distribution).
- **`HaGRID YOLOX-Tiny`:** Trained on **HaGRID** by Kapitanov et al. / hukenovs (`LICENSE-HaGRID.pdf`, CC BY-SA 4.0 variant); ONNX export family by [`cj-mills/yolox-hagrid-onnx`](https://huggingface.co/cj-mills/yolox-hagrid-onnx) and [`mimikHF/yolox-tiny-hagrid-gesture-fixed384-onnx`](https://huggingface.co/mimikHF/yolox-tiny-hagrid-gesture-fixed384-onnx).
