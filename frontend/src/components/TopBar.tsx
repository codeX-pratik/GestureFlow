import { Hand, Layers, ScanSearch } from "lucide-react";
import type { DetectionMode } from "../types/detection";

interface TopBarProps {
  mode: DetectionMode;
  onModeChange: (mode: DetectionMode) => void;
  onGoHome: () => void;
}

const MODE_OPTIONS: Array<{ value: DetectionMode; label: string; icon: typeof Layers }> = [
  { value: "both", label: "Both", icon: Layers },
  { value: "gesture", label: "Gesture", icon: Hand },
  { value: "object", label: "Object", icon: ScanSearch },
];

export function TopBar({ mode, onModeChange, onGoHome }: TopBarProps) {
  return (
    <header className="top-bar">
      <button
        type="button"
        className="brand brand-btn"
        onClick={onGoHome}
        aria-label="Go to landing page"
      >
        <span className="brand-mark" aria-hidden="true">
          <span className="dot dot-gesture" />
          <span className="dot dot-object" />
        </span>
        <span className="brand-name">GestureFlow</span>
      </button>

      <div className="top-controls">
        <div className="segmented" role="group" aria-label="Detection mode">
          {MODE_OPTIONS.map(({ value, label, icon: Icon }) => (
            <button
              key={value}
              type="button"
              className={`seg-btn ${mode === value ? "active" : ""}`}
              onClick={() => onModeChange(value)}
              aria-pressed={mode === value}
            >
              <Icon size={15} />
              <span>{label}</span>
            </button>
          ))}
        </div>
      </div>
    </header>
  );
}
