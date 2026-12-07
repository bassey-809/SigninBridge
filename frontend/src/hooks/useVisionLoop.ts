import { useEffect, useRef, useState, type RefObject } from 'react';
import { extractFeatures } from '../lib/features';
import { drawOverlay } from '../lib/overlay';
import { getEngine, type VisionEngine } from '../lib/vision';
import type { FeatureFrame, RawFrame } from '../types';

export type EngineStatus = 'idle' | 'loading' | 'ready' | 'error';

interface Options {
  video: RefObject<HTMLVideoElement>;
  overlay: RefObject<HTMLCanvasElement>;
  running: boolean;
  showOverlay: boolean;
  /** Called once per NEW video frame. feature is null when no body was found. */
  onFrame: (feature: FeatureFrame | null, raw: RawFrame) => void;
}

/** Runs MediaPipe on every new webcam frame while `running` is true. */
export function useVisionLoop({ video, overlay, running, showOverlay, onFrame }: Options) {
  const [status, setStatus] = useState<EngineStatus>('idle');
  const [error, setError] = useState('');
  const [fps, setFps] = useState(0);
  const onFrameRef = useRef(onFrame);
  onFrameRef.current = onFrame;
  const overlayOn = useRef(showOverlay);
  overlayOn.current = showOverlay;

  useEffect(() => {
    if (!running) return;
    let stopped = false;
    let raf = 0;
    let engine: VisionEngine | null = null;
    let lastVideoTime = -1;
    let frames = 0;
    let windowStart = performance.now();

    setStatus('loading');
    setError('');
    getEngine()
      .then((e) => { if (stopped) return; engine = e; setStatus('ready'); raf = requestAnimationFrame(tick); })
      .catch((e: unknown) => { if (stopped) return; setStatus('error'); setError(e instanceof Error ? e.message : String(e)); });

    function tick() {
      if (stopped) return;
      const v = video.current;
      if (engine && v && v.readyState >= 2 && v.videoWidth > 0 && v.currentTime !== lastVideoTime) {
        lastVideoTime = v.currentTime;
        try {
          const raw = engine.detect(v);
          const feature = extractFeatures(raw, v.videoWidth / v.videoHeight);
          const c = overlay.current;
          if (c) {
            if (c.width !== v.videoWidth || c.height !== v.videoHeight) { c.width = v.videoWidth; c.height = v.videoHeight; }
            drawOverlay(c, overlayOn.current ? raw : null);
          }
          onFrameRef.current(feature, raw);
          frames++;
          const now = performance.now();
          if (now - windowStart >= 1000) { setFps(Math.round((frames * 1000) / (now - windowStart))); frames = 0; windowStart = now; }
        } catch (e) {
          setStatus('error');
          setError(e instanceof Error ? e.message : String(e));
          return;
        }
      }
      raf = requestAnimationFrame(tick);
    }

    return () => {
      stopped = true;
      cancelAnimationFrame(raf);
      const c = overlay.current;
      c?.getContext('2d')?.clearRect(0, 0, c.width, c.height);
      setStatus('idle');
      setFps(0);
    };
  }, [running, video, overlay]);

  return { status, error, fps };
}
