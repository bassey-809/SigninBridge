import { useEffect, useRef, useState, type ReactNode } from 'react';
import { useVisionLoop } from '../hooks/useVisionLoop';
import { useWebcam } from '../hooks/useWebcam';
import type { FeatureFrame, RawFrame } from '../types';

interface Props {
  onFrame: (feature: FeatureFrame | null, raw: RawFrame) => void;
  onActiveChange?: (active: boolean) => void;
  showOverlay: boolean;
  signing: boolean;
  children?: ReactNode;
}

interface Hint { ok: boolean; text: string }

/** Left-hand panel: webcam, landmark overlay, "signing detected" light and a live framing/lighting guide. */
export function WebcamPanel({ onFrame, onActiveChange, showOverlay, signing, children }: Props) {
  const cam = useWebcam();
  const overlayRef = useRef<HTMLCanvasElement>(null);
  const [ratio, setRatio] = useState(16 / 9);
  const [hints, setHints] = useState<Hint[]>([]);
  const seen = useRef({ frames: 0, body: 0 });

  const vision = useVisionLoop({
    video: cam.videoRef,
    overlay: overlayRef,
    running: cam.active,
    showOverlay,
    onFrame: (feature, raw) => {
      seen.current.frames++;
      if (feature) seen.current.body++;
      onFrame(feature, raw);
    },
  });

  useEffect(() => { onActiveChange?.(cam.active); }, [cam.active]); // eslint-disable-line react-hooks/exhaustive-deps

  // Once a second: is the body in view, and is the picture bright enough?
  useEffect(() => {
    if (!cam.active) { setHints([]); return; }
    const canvas = document.createElement('canvas');
    canvas.width = 32; canvas.height = 24;
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    const id = setInterval(() => {
      const v = cam.videoRef.current;
      if (!v || !ctx || v.videoWidth === 0) return;
      ctx.drawImage(v, 0, 0, 32, 24);
      const px = ctx.getImageData(0, 0, 32, 24).data;
      let sum = 0;
      for (let i = 0; i < px.length; i += 4) sum += 0.299 * px[i] + 0.587 * px[i + 1] + 0.114 * px[i + 2];
      const luma = sum / (px.length / 4);
      const { frames, body } = seen.current;
      seen.current = { frames: 0, body: 0 };
      const next: Hint[] = [];
      if (frames > 0) next.push(body / frames > 0.6
        ? { ok: true, text: 'Head and shoulders are in view' }
        : { ok: false, text: 'Move back so your head, shoulders and both hands fit in the picture' });
      next.push(luma < 70 ? { ok: false, text: 'Too dark: face a window or lamp' }
        : luma > 200 ? { ok: false, text: 'Too bright: do not sit with a window behind you' }
        : { ok: true, text: 'Lighting looks good' });
      setHints(next);
    }, 1000);
    return () => clearInterval(id);
  }, [cam.active, cam.videoRef]);

  return (
    <section aria-labelledby="cam-title" className="panel flex flex-col">
      <div className="panel-header">
        <div>
          <h2 id="cam-title" className="panel-title">Signer camera</h2>
          <p className="hint">Sign language to English</p>
        </div>
        {cam.active ? (
          <button className="btn-secondary" onClick={cam.stop}>Stop camera</button>
        ) : (
          <button className="btn-primary" onClick={cam.start} disabled={cam.starting}>
            {cam.starting ? 'Starting…' : 'Start camera'}
          </button>
        )}
      </div>

      <div className="flex flex-col gap-3 p-5">
        <div className="relative w-full overflow-hidden rounded bg-[#0d1117]" style={{ aspectRatio: String(ratio) }}>
          {/* The picture is mirrored (like a mirror) for comfort; landmarks are computed on the true image. */}
          <video ref={cam.videoRef} muted playsInline aria-label="Live camera view"
                 onLoadedMetadata={(e) => { const v = e.currentTarget; if (v.videoWidth) setRatio(v.videoWidth / v.videoHeight); }}
                 className="absolute inset-0 h-full w-full -scale-x-100 object-fill" />
          <canvas ref={overlayRef} aria-hidden="true" className="absolute inset-0 h-full w-full -scale-x-100 object-fill" />
          {!cam.active && (
            <div className="absolute inset-0 flex flex-col items-center justify-center gap-1 p-6 text-center text-slate-300">
              <p className="font-semibold text-white">Camera is off</p>
              <p className="text-sm">Video is processed on this device and is never uploaded.</p>
            </div>
          )}
          {cam.active && (
            <div role="status" className={`absolute left-3 top-3 flex items-center gap-2 rounded-sm px-2.5 py-1 text-sm font-semibold ${signing ? 'bg-ok text-white' : 'bg-black/70 text-white'}`}>
              <span className={`dot ${signing ? 'bg-white' : 'bg-slate-400'}`} aria-hidden="true" />
              {signing ? 'Signing detected' : 'Waiting for a sign'}
            </div>
          )}
          {cam.active && <span className="absolute bottom-2 right-2 rounded-sm bg-black/70 px-2 py-0.5 font-mono text-xs text-white">{vision.fps} fps</span>}
        </div>

        {cam.error && <p role="alert" className="notice-error">{cam.error}</p>}
        {vision.status === 'loading' && <p role="status" className="notice-info">Loading the hand, body and face detectors. The first time takes a few seconds.</p>}
        {vision.status === 'error' && <p role="alert" className="notice-error">Detector problem: {vision.error}</p>}

        <div aria-live="polite">
          {cam.active ? (
            <ul className="flex flex-col gap-1 text-sm">
              {hints.map((h) => (
                <li key={h.text} className={`flex items-center gap-2 ${h.ok ? 'text-muted' : 'font-semibold text-warn'}`}>
                  <span className={`dot ${h.ok ? 'bg-ok' : 'bg-warn-line'}`} aria-hidden="true" />
                  {h.ok ? '' : 'Check: '}{h.text}
                </li>
              ))}
            </ul>
          ) : (
            <details>
              <summary className="cursor-pointer text-sm font-semibold text-brand">Framing and lighting guide</summary>
              <ul className="mt-2 list-disc space-y-1 pl-5 text-sm text-muted">
                <li>Sit about one metre from the camera.</li>
                <li>Keep your head, both shoulders and both hands in the picture.</li>
                <li>Face the light; avoid a window behind you.</li>
                <li>A plain background and contrasting sleeves improve accuracy.</li>
                <li>Raise your hands to chest height to sign; lower them to rest.</li>
              </ul>
            </details>
          )}
        </div>
      </div>
      {children}
    </section>
  );
}
