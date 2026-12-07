/**
 * Cuts the continuous stream of frames into individual signs.
 *
 * A sign starts when the hands are raised and ends when they have been down for a short gap
 * (or the sign runs too long). The caller then trims/resamples the segment and classifies it.
 * The data-collection page uses the SAME trimming code, so training and live use match.
 */
import { END_GAP_FRAMES, MAX_SIGN_FRAMES } from '../config';
import type { FeatureFrame } from '../types';
import { EMPTY_FRAME } from './features';

export class SignSegmenter {
  private buf: FeatureFrame[] = [];
  private gap = 0;
  private active = false;

  constructor(private endGap = END_GAP_FRAMES, private maxFrames = MAX_SIGN_FRAMES) {}

  get isActive(): boolean { return this.active; }

  reset(): void { this.buf = []; this.gap = 0; this.active = false; }

  /** Feed one frame (null = body not found). Returns a finished segment, or null. */
  push(frame: FeatureFrame | null): FeatureFrame[] | null {
    const fr = frame ?? EMPTY_FRAME();
    if (!this.active) {
      if (fr.hands) { this.active = true; this.buf = [fr]; this.gap = 0; }
      return null;
    }
    this.buf.push(fr);
    this.gap = fr.hands ? 0 : this.gap + 1;
    if (this.gap >= this.endGap || this.buf.length >= this.maxFrames) {
      const done = this.buf;
      this.reset();
      return done;
    }
    return null;
  }
}
