import { useCallback, useEffect, useRef, useState } from 'react';

function describeCameraError(e: unknown): string {
  const name = e instanceof DOMException ? e.name : '';
  if (name === 'NotAllowedError') return 'Camera permission was denied. Click the camera icon in the address bar and allow access, then try again.';
  if (name === 'NotFoundError') return 'No camera was found. Plug one in and try again.';
  if (name === 'NotReadableError') return 'The camera is being used by another program. Close it and try again.';
  return e instanceof Error ? e.message : 'The camera could not be started.';
}

/** Opens/closes the webcam and attaches it to a <video> element. Video stays in the browser. */
export function useWebcam() {
  const videoRef = useRef<HTMLVideoElement>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const [active, setActive] = useState(false);
  const [starting, setStarting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const stop = useCallback(() => {
    streamRef.current?.getTracks().forEach((t) => t.stop());
    streamRef.current = null;
    if (videoRef.current) videoRef.current.srcObject = null;
    setActive(false);
  }, []);

  const start = useCallback(async () => {
    setError(null);
    setStarting(true);
    try {
      if (!navigator.mediaDevices?.getUserMedia) throw new Error('This browser cannot use the camera here. Use Chrome or Edge on http://localhost or https://.');
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 30 }, facingMode: 'user' },
        audio: false,
      });
      streamRef.current = stream;
      const video = videoRef.current;
      if (!video) throw new Error('Video element is not ready.');
      video.srcObject = stream;
      await video.play();
      setActive(true);
    } catch (e) {
      setError(describeCameraError(e));
      stop();
    } finally {
      setStarting(false);
    }
  }, [stop]);

  useEffect(() => stop, [stop]); // release the camera when leaving the page

  return { videoRef, active, starting, error, start, stop };
}
