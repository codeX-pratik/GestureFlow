import { useEffect, useRef } from "react";
import { Camera } from "lucide-react";
import type { BoundingBox, Detection } from "../types/detection";
import { computeRenderedMediaRect, projectNormalizedBox } from "../utils/geometry";

interface ViewportProps {
  cameraActive: boolean;
  onStartCamera: () => void;
  videoRef: React.RefObject<HTMLVideoElement | null>;
  videoSize: { width: number; height: number };
  mirrored: boolean;
  cameraError: string | null;
  onVideoLoadedMetadata: () => void;
  onVideoResize: () => void;
  detections: Detection[];
  statusBanner: string | null;
}

const GESTURE_COLOR = "#10b981";
const OBJECT_COLOR = "#f59e0b";
const LERP_ALPHA = 0.38;

interface SmoothedEntry {
  key: string;
  det: Detection;
  current: BoundingBox;
  target: BoundingBox;
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

function boxDistance(a: BoundingBox, b: BoundingBox): number {
  const ax = a.x + a.width / 2;
  const ay = a.y + a.height / 2;
  const bx = b.x + b.width / 2;
  const by = b.y + b.height / 2;
  return Math.hypot(ax - bx, ay - by);
}

export function Viewport({
  cameraActive,
  onStartCamera,
  videoRef,
  videoSize,
  mirrored,
  cameraError,
  onVideoLoadedMetadata,
  onVideoResize,
  detections,
  statusBanner,
}: ViewportProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const smoothedRef = useRef<SmoothedEntry[]>([]);
  const mediaSizeRef = useRef({ w: videoSize.width, h: videoSize.height });
  const mirroredRef = useRef(mirrored);
  const activeRef = useRef(cameraActive);

  mediaSizeRef.current = { w: videoSize.width, h: videoSize.height };
  mirroredRef.current = mirrored;
  activeRef.current = cameraActive;

  // Match incoming detections to existing smoothed boxes by class + nearest center
  useEffect(() => {
    if (!cameraActive || detections.length === 0) {
      smoothedRef.current = [];
      return;
    }

    const prev = smoothedRef.current;
    const usedPrev = new Set<number>();
    const next: SmoothedEntry[] = [];

    for (const det of detections) {
      const clsKey = `${det.kind}:${det.classId}`;
      let bestIdx = -1;
      let bestDist = 0.28; // Snap instead of sweeping across the whole screen on sudden jumps

      for (let i = 0; i < prev.length; i++) {
        if (usedPrev.has(i) || prev[i].key !== clsKey) continue;
        const d = boxDistance(prev[i].current, det.bbox);
        if (d < bestDist) {
          bestDist = d;
          bestIdx = i;
        }
      }

      if (bestIdx >= 0) {
        usedPrev.add(bestIdx);
        next.push({
          key: clsKey,
          det,
          current: prev[bestIdx].current,
          target: det.bbox,
        });
      } else {
        next.push({
          key: clsKey,
          det,
          current: { ...det.bbox },
          target: det.bbox,
        });
      }
    }

    smoothedRef.current = next;
  }, [cameraActive, detections]);

  // 60 FPS canvas render loop with smooth EMA box interpolation
  useEffect(() => {
    const container = containerRef.current;
    const canvas = canvasRef.current;
    if (!container || !canvas) return;

    let rafId = 0;
    let cw = 0;
    let ch = 0;

    const resize = () => {
      const rect = container.getBoundingClientRect();
      const dpr = window.devicePixelRatio || 1;
      cw = Math.max(1, Math.round(rect.width));
      ch = Math.max(1, Math.round(rect.height));
      if (canvas.width !== Math.round(cw * dpr) || canvas.height !== Math.round(ch * dpr)) {
        canvas.width = Math.round(cw * dpr);
        canvas.height = Math.round(ch * dpr);
      }
      const ctx = canvas.getContext("2d");
      if (ctx) ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    };

    resize();
    const ro = new ResizeObserver(resize);
    ro.observe(container);

    const render = () => {
      const ctx = canvas.getContext("2d");
      if (ctx) {
        ctx.clearRect(0, 0, cw, ch);
        const { w: mediaW, h: mediaH } = mediaSizeRef.current;
        const entries = smoothedRef.current;

        if (activeRef.current && mediaW > 0 && mediaH > 0 && entries.length > 0) {
          const mediaRect = computeRenderedMediaRect(cw, ch, mediaW, mediaH, "contain");
          const isMirrored = mirroredRef.current;

          ctx.font = '600 13px "Inter", system-ui, -apple-system, sans-serif';
          ctx.textBaseline = "top";

          for (const entry of entries) {
            entry.current = {
              x: lerp(entry.current.x, entry.target.x, LERP_ALPHA),
              y: lerp(entry.current.y, entry.target.y, LERP_ALPHA),
              width: lerp(entry.current.width, entry.target.width, LERP_ALPHA),
              height: lerp(entry.current.height, entry.target.height, LERP_ALPHA),
            };

            const det = entry.det;
            const color = det.kind === "gesture" ? GESTURE_COLOR : OBJECT_COLOR;
            const box = projectNormalizedBox(entry.current, mediaRect, isMirrored);

            ctx.strokeStyle = color;
            ctx.lineWidth = 2.5;
            ctx.beginPath();
            ctx.roundRect(box.x, box.y, box.width, box.height, 8);
            ctx.stroke();

            ctx.fillStyle = det.kind === "gesture" ? "rgba(16,185,129,0.1)" : "rgba(245,158,11,0.1)";
            ctx.fill();

            // Upright, un-mirrored pill label
            const displayLabel = det.label.replace(/_/g, " ");
            const text = `${displayLabel} · ${Math.round(det.confidence * 100)}%`;
            const textW = ctx.measureText(text).width;
            const padX = 8;
            const pillH = 24;
            const pillW = textW + padX * 2;

            const pillX = Math.max(4, Math.min(cw - pillW - 4, box.x));
            const preferredY = box.y - pillH - 4;
            const pillY = preferredY >= 4 ? preferredY : Math.min(ch - pillH - 4, box.y + 4);

            ctx.fillStyle = color;
            ctx.beginPath();
            ctx.roundRect(pillX, pillY, pillW, pillH, 6);
            ctx.fill();

            ctx.fillStyle = "#081018";
            ctx.fillText(text, pillX + padX, pillY + 5);
          }
        }
      }
      rafId = requestAnimationFrame(render);
    };

    rafId = requestAnimationFrame(render);
    return () => {
      cancelAnimationFrame(rafId);
      ro.disconnect();
    };
  }, []);

  return (
    <main className="viewport" ref={containerRef}>
      <video
        ref={videoRef}
        className={`media-element ${mirrored ? "mirrored" : ""} ${cameraActive ? "" : "hidden-video"}`}
        playsInline
        muted
        autoPlay
        onLoadedMetadata={onVideoLoadedMetadata}
        onResize={onVideoResize}
      />

      {!cameraActive && (
        <div className="empty-state camera-prompt">
          <div className="prompt-icon" aria-hidden="true">
            <Camera size={28} />
          </div>
          <p className="empty-title">Ready for Live Detection</p>
          <p className="empty-sub">
            Start your camera to detect hand gestures (emerald) and everyday objects (amber) in real time.
          </p>
          <button type="button" className="action-btn primary start-btn" onClick={onStartCamera}>
            <Camera size={16} />
            <span>Start Camera</span>
          </button>
        </div>
      )}

      {cameraActive && cameraError && (
        <div className="empty-state">
          <p className="empty-title">Camera unavailable</p>
          <p className="empty-sub">{cameraError}</p>
          <button type="button" className="action-btn primary" onClick={onStartCamera}>
            Try Again
          </button>
        </div>
      )}

      <canvas ref={canvasRef} className="overlay-canvas" aria-hidden="true" />

      {statusBanner && (
        <div className="status-banner" role="status">
          <span>{statusBanner}</span>
        </div>
      )}
    </main>
  );
}
