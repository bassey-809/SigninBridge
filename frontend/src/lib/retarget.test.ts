import { Bone, Group, Vector3 } from 'three';
import { describe, expect, it } from 'vitest';
import { BLOCKS, FEATURE_DIM } from '../config';
import { POSE_Z_SCALE, applyFrame, boneKey, buildRig, type Rig } from './retarget';
import { REST_FRAME } from './features';

/** A small T-pose skeleton with Mixamo names: arms along x, fingers along x, head up. */
function makeRig(): Rig {
  const root = new Group();
  const bone = (name: string, parent: Bone | Group, x: number, y: number, z = 0) => {
    const b = new Bone(); b.name = `mixamorig:${name}`; b.position.set(x, y, z); parent.add(b); return b;
  };
  const hips = bone('Hips', root, 0, 1);
  const spine = bone('Spine', hips, 0, 0.4);
  const head = bone('Head', spine, 0, 0.3);
  bone('HeadTop_End', head, 0, 0.2);
  for (const [side, s] of [['Left', 1], ['Right', -1]] as const) {
    const arm = bone(`${side}Arm`, spine, 0.2 * s, 0.2);
    const fore = bone(`${side}ForeArm`, arm, 0.3 * s, 0);
    const hand = bone(`${side}Hand`, fore, 0.25 * s, 0);
    // knuckles spread along z (index in front, little finger behind), fingers point along x
    const fingers = { Thumb: 0.03, Index: 0.02, Middle: 0, Ring: -0.02, Pinky: -0.04 };
    for (const [f, z] of Object.entries(fingers)) {
      let parent: Bone = bone(`${side}Hand${f}1`, hand, 0.08 * s, 0, z);
      for (let k = 2; k <= 4; k++) parent = bone(`${side}Hand${f}${k}`, parent, 0.03 * s, 0);
    }
  }
  root.updateMatrixWorld(true);
  return buildRig(root)!;
}

const dir = (rig: Rig, a: string, b: string) =>
  rig.bones.get(b)!.getWorldPosition(new Vector3()).sub(rig.bones.get(a)!.getWorldPosition(new Vector3())).normalize();
/** Feature-space (x right, y down, z away) -> scene direction (x right, y up, z toward camera). */
const scene = (x: number, y: number, z = 0) => new Vector3(x, -y, -z).normalize();

/** Rest frame with a hand: a flat hand pointing straight up with the palm facing the camera. */
function frameWithHand(block: { start: number }): number[] {
  const f = [...REST_FRAME];
  const wrist = [0.66, -0.4];                 // feature coords: raised to the side of the face
  const put = (j: number, x: number, y: number, z = 0) => { f[block.start + j * 3] = x; f[block.start + j * 3 + 1] = y; f[block.start + j * 3 + 2] = z; };
  put(0, wrist[0], wrist[1]);
  // knuckles across x (index nearer the body), fingers pointing up (negative feature y)
  const base: Record<number, number> = { 1: 0.06, 5: 0.03, 9: 0, 13: -0.03, 17: -0.06 };
  for (const [b, dx] of Object.entries(base)) {
    for (let k = 0; k < 4; k++) put(Number(b) + k, wrist[0] - dx, wrist[1] - 0.15 - 0.05 * k);
  }
  return f;
}

describe('retarget', () => {
  it('strips the Mixamo prefix in either export style', () => {
    expect(boneKey('mixamorig:LeftArm')).toBe('LeftArm');
    expect(boneKey('mixamorigLeftArm')).toBe('LeftArm');
    expect(boneKey('LeftArm')).toBe('LeftArm');
  });

  it('refuses a model without an arm skeleton', () => {
    expect(buildRig(new Group())).toBeNull();
  });

  it('points upper arms and forearms along the tracked segments, each side to its own arm', () => {
    const rig = makeRig();
    const f = new Array<number>(FEATURE_DIM).fill(0);
    const pose: [number, number, number][] = [[0, -0.9, 0], [0.5, 0, 0], [-0.5, 0, 0], [0.9, 0.6, 0], [-0.6, 1, 0], [0.3, 0.2, -2], [-0.65, 2, 0]];
    pose.forEach(([x, y, z], i) => { f[i * 3] = x; f[i * 3 + 1] = y; f[i * 3 + 2] = z; });
    applyFrame(rig, f);
    expect(dir(rig, 'LeftArm', 'LeftForeArm').distanceTo(scene(0.4, 0.6))).toBeLessThan(1e-6);
    expect(dir(rig, 'RightArm', 'RightForeArm').distanceTo(scene(-0.1, 1))).toBeLessThan(1e-6);
    // left forearm reaches forward: body depth is scaled down by POSE_Z_SCALE
    expect(dir(rig, 'LeftForeArm', 'LeftHand').distanceTo(scene(-0.6, -0.4, -2 * POSE_Z_SCALE))).toBeLessThan(1e-6);
  });

  it('shapes the hand: fingers follow the landmarks and the palm faces the right way', () => {
    const rig = makeRig();
    applyFrame(rig, frameWithHand(BLOCKS.left));
    for (const finger of ['Index', 'Middle', 'Pinky']) {
      expect(dir(rig, `LeftHand${finger}1`, `LeftHand${finger}2`).distanceTo(scene(0, -1))).toBeLessThan(1e-6);
    }
    // index knuckle sits nearer the body centre (smaller x) than the little-finger knuckle
    const index = rig.bones.get('LeftHandIndex1')!.getWorldPosition(new Vector3());
    const pinky = rig.bones.get('LeftHandPinky1')!.getWorldPosition(new Vector3());
    expect(index.x).toBeLessThan(pinky.x);
    // the untracked right hand keeps its rest shape
    expect(rig.bones.get('RightHandIndex1')!.quaternion.angleTo(rig.rest.get(rig.bones.get('RightHandIndex1')!)!)).toBe(0);
  });

  it('adds fingertip markers when the model has no end bones, so the last segment still bends', () => {
    const rig = makeRig();
    for (const side of ['Left', 'Right']) {
      for (const f of ['Thumb', 'Index', 'Middle', 'Ring', 'Pinky']) {
        const tip = rig.bones.get(`${side}Hand${f}4`)!;
        tip.removeFromParent();
      }
    }
    const trimmed = buildRig(rig.root)!;
    expect(trimmed.tips.size).toBe(10);
    applyFrame(trimmed, frameWithHand(BLOCKS.left));
    const seg3 = trimmed.tips.get('LeftHandIndex4')!.getWorldPosition(new Vector3())
      .sub(trimmed.bones.get('LeftHandIndex3')!.getWorldPosition(new Vector3())).normalize();
    expect(seg3.distanceTo(scene(0, -1))).toBeLessThan(1e-6);
  });

  it('returns to the rest pose for an empty frame', () => {
    const rig = makeRig();
    applyFrame(rig, frameWithHand(BLOCKS.left));
    applyFrame(rig, new Array<number>(FEATURE_DIM).fill(0));
    rig.rest.forEach((q, b) => expect(b.quaternion.angleTo(q)).toBeLessThan(1e-9));
  });
});
