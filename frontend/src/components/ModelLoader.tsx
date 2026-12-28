import type { OnDeviceLoadProgress } from "../types/detection";

interface ModelLoaderProps {
  progress: OnDeviceLoadProgress;
  onRetry: () => void;
}

export function ModelLoader({ progress, onRetry }: ModelLoaderProps) {
  if (progress.stage === "idle" || progress.stage === "ready") return null;

  if (progress.stage === "error") {
    return (
      <div className="loader-overlay" role="dialog" aria-modal="false" aria-label="Loading error">
        <div className="loader-card">
          <h2 className="loader-title">Unable to start detection</h2>
          <p className="loader-error">{progress.error ?? "Something went wrong. Please try again."}</p>
          <div className="loader-actions">
            <button type="button" className="action-btn primary" onClick={onRetry}>
              Retry
            </button>
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className="loader-overlay" role="status" aria-live="polite" aria-label="Loading">
      <div className="spinner-wrap">
        <span className="spinner-ring" aria-hidden="true" />
        <span className="spinner-label">Loading…</span>
      </div>
    </div>
  );
}
