import { ArrowRight, Camera, Cpu, Hand, Lock, ScanSearch } from "lucide-react";

interface LandingPageProps {
  onLaunch: () => void;
}

const GESTURE_CHIPS = [
  "like",
  "dislike",
  "peace",
  "ok",
  "palm",
  "fist",
  "stop",
  "call",
  "rock",
  "one",
  "two up",
  "three",
  "four",
  "mute",
];

export function LandingPage({ onLaunch }: LandingPageProps) {
  return (
    <div className="landing-page">
      <header className="landing-nav">
        <div className="brand">
          <span className="brand-mark" aria-hidden="true">
            <span className="dot dot-gesture" />
            <span className="dot dot-object" />
          </span>
          <span className="brand-name">GestureFlow</span>
        </div>

        <button type="button" className="nav-cta" onClick={onLaunch}>
          <Camera size={15} />
          <span>Open Camera</span>
        </button>
      </header>

      <main className="landing-main">
        <section className="hero">
          <div className="hero-copy">
            <span className="hero-eyebrow">
              <span className="dot dot-gesture" />
              Real-Time Computer Vision · PC &amp; Mobile
            </span>
            <h1 className="hero-title">
              Hand gestures &amp; objects,
              <span className="hero-gradient"> detected together live.</span>
            </h1>
            <p className="hero-subtitle">
              GestureFlow combines <strong>HaGRID YOLOX-Tiny</strong> (18 hand gestures) and{" "}
              <strong>YOLO11n</strong> (80 everyday objects) right in your browser—with crisp
              bounding boxes and confidence scores on every frame.
            </p>
            <div className="hero-actions">
              <button type="button" className="hero-cta-primary" onClick={onLaunch}>
                <Camera size={18} />
                <span>Launch Live Camera</span>
                <ArrowRight size={17} />
              </button>
              <a href="#features" className="hero-cta-secondary">
                See how it works
              </a>
            </div>
            <div className="hero-metrics">
              <div>
                <strong>18</strong>
                <span>Hand gestures</span>
              </div>
              <div>
                <strong>80</strong>
                <span>Object classes</span>
              </div>
              <div>
                <strong>100%</strong>
                <span>On-device privacy</span>
              </div>
            </div>
          </div>
        </section>

        <section id="features" className="features-section">
          <div className="feature-grid">
            <article className="feature-card">
              <div className="feature-icon icon-gesture">
                <Hand size={22} />
              </div>
              <h3>HaGRID Gesture Recognition</h3>
              <p>
                Recognizes thumbs up, peace, palm, fist, ok, stop, call, rock, finger counts, and
                more with instant emerald bounding boxes.
              </p>
            </article>

            <article className="feature-card">
              <div className="feature-icon icon-object">
                <ScanSearch size={22} />
              </div>
              <h3>YOLO11n Object Detection</h3>
              <p>
                Spots 80 everyday COCO objects—people, phones, laptops, cups, bottles, and chairs—with
                sharp amber boxes and live confidence %.
              </p>
            </article>

            <article className="feature-card">
              <div className="feature-icon icon-device">
                <Cpu size={22} />
              </div>
              <h3>Built for PC &amp; Mobile</h3>
              <p>
                Runs directly on your device with WebGPU and smooth WASM fallback, front/back camera
                flipping, and upright labels on selfie cameras.
              </p>
            </article>

            <article className="feature-card">
              <div className="feature-icon icon-private">
                <Lock size={22} />
              </div>
              <h3>Private by Default</h3>
              <p>
                Your camera stream stays inside your browser—nothing is recorded, saved, or uploaded
                while using live detection.
              </p>
            </article>
          </div>
        </section>

        <section className="gestures-section">
          <div className="section-head">
            <h2>Supported Hand Gestures</h2>
            <p>Pretrained on HaGRID with automatic confidence filtering.</p>
          </div>
          <div className="chips-wrap">
            {GESTURE_CHIPS.map((chip) => (
              <span key={chip} className="gesture-chip">
                {chip}
              </span>
            ))}
          </div>
        </section>

        <section className="bottom-cta">
          <h2>Ready to try it?</h2>
          <p>No signup, no install—just open your camera and start detecting.</p>
          <button type="button" className="hero-cta-primary" onClick={onLaunch}>
            <Camera size={18} />
            <span>Start Camera Now</span>
            <ArrowRight size={17} />
          </button>
        </section>
      </main>

      <footer className="landing-footer">
        <span>GestureFlow · Pretrained ONNX Vision</span>
        <span>Models: YOLO11n (COCO) · HaGRID YOLOX-Tiny</span>
      </footer>
    </div>
  );
}
