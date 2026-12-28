import { Camera, CameraOff, Pause, Play, RefreshCw } from "lucide-react";

interface ControlBarProps {
  cameraActive: boolean;
  onStartCamera: () => void;
  onStopCamera: () => void;
  confidence: number;
  onConfidenceChange: (value: number) => void;
  paused: boolean;
  onTogglePause: () => void;
  showFlip: boolean;
  onFlipCamera: () => void;
  fps: number | null;
}

export function ControlBar({
  cameraActive,
  onStartCamera,
  onStopCamera,
  confidence,
  onConfidenceChange,
  paused,
  onTogglePause,
  showFlip,
  onFlipCamera,
  fps,
}: ControlBarProps) {
  return (
    <div className="control-bar">
      <div className="control-group">
        {cameraActive ? (
          <button
            type="button"
            className="action-btn danger"
            onClick={onStopCamera}
            aria-label="Stop camera"
          >
            <CameraOff size={15} />
            <span>Stop</span>
          </button>
        ) : (
          <button
            type="button"
            className="action-btn primary"
            onClick={onStartCamera}
            aria-label="Start camera"
          >
            <Camera size={15} />
            <span>Start</span>
          </button>
        )}

        {cameraActive && (
          <>
            {showFlip && (
              <button
                type="button"
                className="action-btn"
                onClick={onFlipCamera}
                aria-label="Flip camera"
              >
                <RefreshCw size={15} />
                <span>Flip</span>
              </button>
            )}
            <button
              type="button"
              className="action-btn"
              onClick={onTogglePause}
              aria-label={paused ? "Resume detection" : "Pause detection"}
            >
              {paused ? <Play size={15} /> : <Pause size={15} />}
              <span>{paused ? "Resume" : "Pause"}</span>
            </button>
          </>
        )}
      </div>

      <div className="control-group right-group">
        <label className="slider-wrap">
          <span className="slider-label">Conf {Math.round(confidence * 100)}%</span>
          <input
            type="range"
            min={0.15}
            max={0.9}
            step={0.05}
            value={confidence}
            onChange={(e) => onConfidenceChange(Number(e.target.value))}
            aria-label="Minimum confidence threshold"
          />
        </label>

        <span className="metric-pill">
          {!cameraActive || fps === null ? "—" : `${fps} FPS`}
        </span>
      </div>
    </div>
  );
}
