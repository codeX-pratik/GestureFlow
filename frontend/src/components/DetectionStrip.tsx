import { Info } from "lucide-react";
import type { Detection } from "../types/detection";

interface DetectionStripProps {
  detections: Detection[];
}

export function DetectionStrip({ detections }: DetectionStripProps) {
  return (
    <footer className="detection-strip" aria-live="polite">
      <div className="strip-label" title="Percentages represent each model's confidence score for that detection.">
        <span>Active</span>
        <Info size={13} />
      </div>

      <div className="pills-row">
        {detections.length === 0 ? (
          <span className="empty-pill">No gestures or objects above threshold</span>
        ) : (
          detections.map((det) => (
            <span
              key={`${det.kind}-${det.classId}-${det.id}`}
              className={`det-pill ${det.kind === "gesture" ? "pill-gesture" : "pill-object"}`}
            >
              <span className="pill-dot" aria-hidden="true" />
              <span className="pill-name">{det.label.replace(/_/g, " ")}</span>
              <span className="pill-score">{Math.round(det.confidence * 100)}%</span>
            </span>
          ))
        )}
      </div>
    </footer>
  );
}
