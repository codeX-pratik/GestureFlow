import { useCallback, useEffect, useRef, useState } from "react";
import { ControlBar } from "./components/ControlBar";
import { DetectionStrip } from "./components/DetectionStrip";
import { LandingPage } from "./components/LandingPage";
import { ModelLoader } from "./components/ModelLoader";
import { TopBar } from "./components/TopBar";
import { Viewport } from "./components/Viewport";
import { useCamera } from "./hooks/useCamera";
import type {
  Detection,
  DetectionMode,
  OnDeviceLoadProgress,
} from "./types/detection";
import { OnDeviceEngine } from "./vision/engine";
import { InferenceScheduler } from "./vision/scheduler";

const DEFAULT_CONFIDENCE = 0.45;
const IOU_THRESHOLD = 0.45;

export function App() {
  const [view, setView] = useState<"landing" | "app">("landing");
  const [mode, setMode] = useState<DetectionMode>("both");
  const [cameraActive, setCameraActive] = useState(false);
  const [confidence, setConfidence] = useState<number>(DEFAULT_CONFIDENCE);
  const [paused, setPaused] = useState(false);

  const [detections, setDetections] = useState<Detection[]>([]);
  const [fps, setFps] = useState<number | null>(null);
  const [statusBanner, setStatusBanner] = useState<string | null>(null);

  const [loadProgress, setLoadProgress] = useState<OnDeviceLoadProgress>({
    stage: "idle",
    label: "",
    percent: 0,
  });

  const engineRef = useRef<OnDeviceEngine | null>(null);
  const schedulerRef = useRef<InferenceScheduler>(new InferenceScheduler(350));
  const modeRef = useRef(mode);
  const confRef = useRef(confidence);
  const pausedRef = useRef(paused);

  modeRef.current = mode;
  confRef.current = confidence;
  pausedRef.current = paused;

  const cameraWanted = cameraActive && loadProgress.stage === "ready";
  const camera = useCamera(cameraWanted);

  const initEngine = useCallback(async () => {
    if (!engineRef.current) {
      engineRef.current = new OnDeviceEngine();
    }
    if (engineRef.current.isReady) {
      setLoadProgress({
        stage: "ready",
        label: "Models ready",
        percent: 100,
        provider: engineRef.current.provider,
      });
      return;
    }
    try {
      await engineRef.current.load(setLoadProgress);
      setStatusBanner(null);
    } catch {
      // Progress overlay already displays the actionable error message.
    }
  }, []);

  // Preload silently in the background once the landing page renders
  useEffect(() => {
    const timer = window.setTimeout(() => {
      void initEngine();
    }, 250);
    return () => window.clearTimeout(timer);
  }, [initEngine]);

  useEffect(() => {
    if (cameraActive && !engineRef.current?.isReady) {
      void initEngine();
    }
  }, [cameraActive, initEngine]);

  useEffect(() => {
    schedulerRef.current.reset();
    setDetections([]);
    setFps(null);
  }, [mode, cameraActive]);

  const handleStartCamera = useCallback(() => {
    setPaused(false);
    setStatusBanner(null);
    setCameraActive(true);
  }, []);

  const handleStopCamera = useCallback(() => {
    setCameraActive(false);
    setPaused(false);
    setDetections([]);
    setFps(null);
    setStatusBanner(null);
  }, []);

  // Live camera detection loop (runs automatically on-device for smooth FPS)
  useEffect(() => {
    if (!cameraWanted || !camera.isReady) return;

    let cancelled = false;
    let rafId = 0;
    let inFlight = false;
    let framesInWindow = 0;
    let windowStart = performance.now();

    const tick = async () => {
      if (cancelled) return;

      if (pausedRef.current || inFlight) {
        rafId = requestAnimationFrame(() => void tick());
        return;
      }

      const video = camera.videoRef.current;
      const vision = engineRef.current;
      if (!video || video.readyState < 2 || video.videoWidth === 0 || !vision || !vision.isReady) {
        rafId = requestAnimationFrame(() => void tick());
        return;
      }

      inFlight = true;
      try {
        const tasks = schedulerRef.current.nextTasks(modeRef.current, vision.shouldInterleave);
        for (const task of tasks) {
          const res = await vision.runTask(
            task,
            video,
            video.videoWidth,
            video.videoHeight,
            confRef.current,
            IOU_THRESHOLD
          );
          schedulerRef.current.record(task, res.detections, performance.now());
        }
        if (!cancelled) {
          setDetections(schedulerRef.current.merged(performance.now(), modeRef.current));
          framesInWindow += 1;
          const elapsed = performance.now() - windowStart;
          if (elapsed >= 800) {
            setFps(Math.round((framesInWindow * 1000) / elapsed));
            framesInWindow = 0;
            windowStart = performance.now();
          }
        }
      } catch (err) {
        if (!cancelled) {
          setStatusBanner(err instanceof Error ? err.message : "Detection error.");
        }
      } finally {
        inFlight = false;
        if (!cancelled) {
          rafId = requestAnimationFrame(() => void tick());
        }
      }
    };

    void tick();

    return () => {
      cancelled = true;
      cancelAnimationFrame(rafId);
    };
  }, [cameraWanted, camera.isReady, camera.videoRef]);

  const handleGoHome = useCallback(() => {
    setCameraActive(false);
    setPaused(false);
    setDetections([]);
    setFps(null);
    setStatusBanner(null);
    setView("landing");
  }, []);

  const handleLaunchFromLanding = useCallback(() => {
    setView("app");
    setPaused(false);
    setStatusBanner(null);
    setCameraActive(true);
  }, []);

  const filteredDetections = detections.filter((d) => d.confidence >= confidence);

  if (view === "landing") {
    return <LandingPage onLaunch={handleLaunchFromLanding} />;
  }

  return (
    <div className="app-shell">
      <TopBar mode={mode} onModeChange={setMode} onGoHome={handleGoHome} />

      <Viewport
        cameraActive={cameraActive}
        onStartCamera={handleStartCamera}
        videoRef={camera.videoRef}
        videoSize={camera.videoSize}
        mirrored={camera.mirrored}
        cameraError={camera.error}
        onVideoLoadedMetadata={camera.handleLoadedMetadata}
        onVideoResize={camera.handleVideoResize}
        detections={filteredDetections}
        statusBanner={statusBanner}
      />

      <ControlBar
        cameraActive={cameraActive}
        onStartCamera={handleStartCamera}
        onStopCamera={handleStopCamera}
        confidence={confidence}
        onConfidenceChange={setConfidence}
        paused={paused}
        onTogglePause={() => setPaused((p) => !p)}
        showFlip={camera.hasMultipleCameras || /Mobi|Android|iPhone|iPad/i.test(navigator.userAgent)}
        onFlipCamera={camera.flipCamera}
        fps={fps}
      />

      <DetectionStrip detections={filteredDetections} />

      {cameraActive && (
        <ModelLoader progress={loadProgress} onRetry={() => void initEngine()} />
      )}
    </div>
  );
}
export default App;
