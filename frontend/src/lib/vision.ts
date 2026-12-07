/**
 * MediaPipe Tasks Vision wrapper: hand + pose + face landmarkers running in the browser.
 * Video frames never leave the device; only the model files / WASM are downloaded
 * (from a CDN by default, or from /mediapipe if you ran "npm run fetch-assets").
 *
 * (Google's all-in-one "Holistic" is not available in the Tasks Vision web API, so we run the three landmarkers.)
 */
import { FaceLandmarker, FilesetResolver, HandLandmarker, PoseLandmarker } from '@mediapipe/tasks-vision';
import { MEDIAPIPE } from '../config';
import type { Landmark, RawFrame } from '../types';

export class VisionEngine {
  private lastTs = 0;
  private count = 0;
  private lastFace: Landmark[] | null = null;

  private constructor(
    private hand: HandLandmarker,
    private pose: PoseLandmarker,
    private face: FaceLandmarker,
  ) {}

  static async create(): Promise<VisionEngine> {
    const fileset = await FilesetResolver.forVisionTasks(MEDIAPIPE.wasmBase);
    const build = (delegate: 'GPU' | 'CPU') =>
      Promise.all([
        HandLandmarker.createFromOptions(fileset, {
          baseOptions: { modelAssetPath: MEDIAPIPE.hand, delegate },
          runningMode: 'VIDEO',
          numHands: 2,
        }),
        PoseLandmarker.createFromOptions(fileset, {
          baseOptions: { modelAssetPath: MEDIAPIPE.pose, delegate },
          runningMode: 'VIDEO',
          numPoses: 1,
        }),
        FaceLandmarker.createFromOptions(fileset, {
          baseOptions: { modelAssetPath: MEDIAPIPE.face, delegate },
          runningMode: 'VIDEO',
          numFaces: 1,
        }),
      ]);
    let models: Awaited<ReturnType<typeof build>>;
    try {
      models = await build('GPU');
    } catch {
      models = await build('CPU'); // some laptops have no usable WebGL/GPU delegate
    }
    return new VisionEngine(models[0], models[1], models[2]);
  }

  /** Run all detectors on the current video frame. Timestamps must strictly increase. */
  detect(video: HTMLVideoElement): RawFrame {
    let ts = performance.now();
    if (ts <= this.lastTs) ts = this.lastTs + 1;
    this.lastTs = ts;

    const hands = this.hand.detectForVideo(video, ts);
    const pose = this.pose.detectForVideo(video, ts);
    if (this.count++ % MEDIAPIPE.faceEvery === 0) {
      const face = this.face.detectForVideo(video, ts);
      this.lastFace = (face.faceLandmarks[0] as Landmark[] | undefined) ?? null;
    }
    return {
      pose: (pose.landmarks[0] as Landmark[] | undefined) ?? null,
      hands: hands.landmarks as Landmark[][],
      face: this.lastFace,
    };
  }

  close(): void {
    this.hand.close();
    this.pose.close();
    this.face.close();
  }
}

let enginePromise: Promise<VisionEngine> | null = null;

/** One shared engine for the whole app (loading the models takes a few seconds). */
export function getEngine(): Promise<VisionEngine> {
  if (!enginePromise) {
    enginePromise = VisionEngine.create().catch((e) => {
      enginePromise = null; // allow a retry
      throw e;
    });
  }
  return enginePromise;
}
