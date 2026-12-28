import { useCallback, useEffect, useRef, useState } from "react";

export type FacingMode = "user" | "environment";

function isMobileViewport(): boolean {
  if (typeof window === "undefined") return false;
  return window.matchMedia("(max-width: 768px)").matches || /Mobi|Android|iPhone|iPad/i.test(navigator.userAgent);
}

export function useCamera(enabled: boolean) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const [facingMode, setFacingMode] = useState<FacingMode>(() =>
    isMobileViewport() ? "environment" : "user"
  );
  const [hasMultipleCameras, setHasMultipleCameras] = useState(false);
  const [isReady, setIsReady] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [videoSize, setVideoSize] = useState({ width: 0, height: 0 });

  const stopStream = useCallback(() => {
    if (streamRef.current) {
      for (const track of streamRef.current.getTracks()) {
        track.stop();
      }
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    setIsReady(false);
  }, []);

  const refreshDevices = useCallback(async () => {
    if (!navigator.mediaDevices?.enumerateDevices) return;
    try {
      const devices = await navigator.mediaDevices.enumerateDevices();
      const videoInputs = devices.filter((d) => d.kind === "videoinput");
      setHasMultipleCameras(videoInputs.length > 1);
    } catch {
      // Ignore permission/enumeration limitations
    }
  }, []);

  useEffect(() => {
    if (!enabled) {
      stopStream();
      setError(null);
      return;
    }

    let cancelled = false;

    async function start() {
      stopStream();
      setError(null);

      if (!navigator.mediaDevices?.getUserMedia) {
        setError("Camera API unavailable. Open GestureFlow over HTTPS (Vercel/localhost) to enable live camera.");
        return;
      }

      const mobile = isMobileViewport();
      const constraints: MediaStreamConstraints = {
        audio: false,
        video: {
          facingMode: { ideal: facingMode },
          width: { ideal: mobile ? 640 : 1280, max: mobile ? 720 : 1280 },
          height: { ideal: mobile ? 480 : 720, max: mobile ? 720 : 720 },
        },
      };

      try {
        const stream = await navigator.mediaDevices.getUserMedia(constraints);
        if (cancelled) {
          stream.getTracks().forEach((t) => t.stop());
          return;
        }
        streamRef.current = stream;
        const video = videoRef.current;
        if (video) {
          video.srcObject = stream;
          await video.play();
          if (cancelled) {
            stream.getTracks().forEach((t) => t.stop());
            return;
          }
          setVideoSize({ width: video.videoWidth, height: video.videoHeight });
          setIsReady(true);
        }
        await refreshDevices();
      } catch (err) {
        if (cancelled) return;
        const message =
          err instanceof Error && err.name === "NotAllowedError"
            ? "Camera permission denied. Allow camera access or switch to Photo mode."
            : err instanceof Error && err.name === "NotFoundError"
              ? "No camera found on this device. Switch to Photo mode to upload an image."
              : "Could not start the camera. Check permissions or try Photo mode.";
        setError(message);
      }
    }

    void start();

    return () => {
      cancelled = true;
      stopStream();
    };
  }, [enabled, facingMode, stopStream, refreshDevices]);

  const flipCamera = useCallback(() => {
    setFacingMode((prev) => (prev === "user" ? "environment" : "user"));
  }, []);

  const handleLoadedMetadata = useCallback(() => {
    const video = videoRef.current;
    if (video && video.videoWidth > 0 && video.videoHeight > 0) {
      setVideoSize({ width: video.videoWidth, height: video.videoHeight });
    }
  }, []);

  const handleVideoResize = useCallback(() => {
    const video = videoRef.current;
    if (video && video.videoWidth > 0 && video.videoHeight > 0) {
      setVideoSize({ width: video.videoWidth, height: video.videoHeight });
    }
  }, []);

  return {
    videoRef,
    facingMode,
    mirrored: facingMode === "user",
    hasMultipleCameras,
    isReady,
    error,
    videoSize,
    flipCamera,
    handleLoadedMetadata,
    handleVideoResize,
  };
}
