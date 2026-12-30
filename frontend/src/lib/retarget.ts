/**
 * Drives a rigged 3D human (Mixamo-style skeleton) from one feature frame: the same 180 landmark numbers
 * the recogniser reads and the sign library stores (see lib/features.ts).
 *
 * Method: every frame starts from the model's rest pose. Each bone is then turned, parent first, so that
 * it points the same way as the matching segment between two tracked landmarks (upper arm = shoulder ->
 * elbow, forearm = elbow -> wrist, each finger segment = joint -> next joint). Only directions are used,
 * so the model's own proportions are kept. The hand also gets its roll from the palm (index -> little
 * finger knuckles), and the head follows the face (eyes and lips).
 *
 * Space: feature x points to the viewer's right (the signer's left), y points down, z points away from
 * the camera. The 3D scene uses y up and z towards the camera, with the model facing the camera.
 */
import { Matrix4, Object3D, Quaternion, Vector3, type Bone } from 'three';
import { BLOCKS } from '../config';

/** MediaPipe's depth for body points is exaggerated and noisy: scale it down and cap it (shoulder widths). */
export const POSE_Z_SCALE = 0.35;
export const POSE_Z_MAX = 1.5;
/** How strongly the head follows the face (1 = fully). Face depth is noisy, so it is damped. */
export const HEAD_FOLLOW = 0.6;

const SIDES = ['Left', 'Right'] as const;
type Side = (typeof SIDES)[number];
const FINGERS = ['Thumb', 'Index', 'Middle', 'Ring', 'Pinky'] as const;
/** First landmark of each finger chain (MediaPipe hand: thumb 1-4, index 5-8, middle 9-12, ring 13-16, little 17-20). */
const FINGER_BASE = { Thumb: 1, Index: 5, Middle: 9, Ring: 13, Pinky: 17 } as const;

/** Bone names used, without the "mixamorig" prefix. */
const REQUIRED = ['Head', ...SIDES.flatMap((s) => [`${s}Arm`, `${s}ForeArm`, `${s}Hand`])];

export interface Rig {
  root: Object3D;
  bones: Map<string, Bone>;
  rest: Map<Bone, Quaternion>;
  /** Fingertip markers added for models whose last finger bone has no end bone (e.g. "LeftHandIndex4"). */
  tips: Map<string, Object3D>;
}

/** "mixamorig:LeftArm", "mixamorigLeftArm" and "LeftArm" all become "LeftArm". */
export const boneKey = (name: string) => name.replace(/^mixamorig[:_]?/i, '');

/** Finds the skeleton in a loaded model. Returns null if a required bone is missing. */
export function buildRig(root: Object3D): Rig | null {
  const bones = new Map<string, Bone>();
  root.traverse((o) => { if ((o as Bone).isBone) bones.set(boneKey(o.name), o as Bone); });
  if (!REQUIRED.every((k) => bones.has(k))) return null;
  const rest = new Map<Bone, Quaternion>();
  bones.forEach((b) => rest.set(b, b.quaternion.clone()));
  // A last finger segment needs a point to aim at. Where the model has no end bone, add a marker that
  // continues the previous segment's direction by the same length.
  const tips = new Map<string, Object3D>();
  for (const side of SIDES) {
    for (const finger of FINGERS) {
      for (let seg = 3; seg >= 1; seg--) {
        const bone = bones.get(`${side}Hand${finger}${seg}`);
        if (!bone) continue;
        const key = `${side}Hand${finger}${seg + 1}`;
        if (!bones.has(key)) {
          const tip = new Object3D();
          tip.name = `${key}_tip`;
          tip.position.copy(bone.position).applyQuaternion(bone.quaternion.clone().invert());
          bone.add(tip);
          tips.set(key, tip);
        }
        break;
      }
    }
  }
  root.updateMatrixWorld(true);
  return { root, bones, rest, tips };
}

// ------------------------------------------------------------------------------------- landmarks
const clampZ = (z: number) => Math.max(-POSE_Z_MAX, Math.min(POSE_Z_MAX, z));
const present = (f: number[], start: number, len: number) => {
  for (let i = start; i < start + len; i++) if (f[i] !== 0) return true;
  return false;
};
/** Body point k (0 nose, 1/2 shoulders, 3/4 elbows, 5/6 wrists; odd = signer's left) in scene space. */
const posePoint = (f: number[], k: number) => new Vector3(f[k * 3], -f[k * 3 + 1], -clampZ(f[k * 3 + 2] * POSE_Z_SCALE));
/** The 21 points of one hand in scene space, or null if the hand is not tracked in this frame. */
function handPoints(f: number[], side: Side): Vector3[] | null {
  const block = side === 'Left' ? BLOCKS.left : BLOCKS.right;
  if (!present(f, block.start, block.len)) return null;
  return Array.from({ length: 21 }, (_, j) => {
    const i = block.start + j * 3;
    return new Vector3(f[i], -f[i + 1], -f[i + 2]);
  });
}
/** Face point by position in FACE_IDX (0 nose, 1/2 lips, 3/4 mouth corners, 5/6 eye corners, ...). */
const facePoint = (f: number[], k: number) => {
  const i = BLOCKS.face.start + k * 3;
  return new Vector3(f[i], -f[i + 1], -f[i + 2] * POSE_Z_SCALE);
};

// ------------------------------------------------------------------------------------- bone maths
const _a = new Vector3();
const _b = new Vector3();
const _q = new Quaternion();
const _world = new Quaternion();
const _parent = new Quaternion();

/** Turn `bone` in world space by `delta`, then refresh it and its children. */
function rotateWorld(bone: Bone, delta: Quaternion): void {
  bone.getWorldQuaternion(_world).premultiply(delta);
  if (bone.parent) bone.parent.getWorldQuaternion(_parent);
  else _parent.identity();
  bone.quaternion.copy(_parent.invert().multiply(_world));
  bone.updateMatrixWorld(true);
}

/** Turn `bone` so the direction from it to `child` matches `target` (shortest rotation). */
export function aim(bone: Bone, child: Object3D, target: Vector3): void {
  if (target.lengthSq() < 1e-10) return;
  bone.getWorldPosition(_a);
  child.getWorldPosition(_b);
  const current = _b.sub(_a);
  if (current.lengthSq() < 1e-12) return;
  rotateWorld(bone, _q.setFromUnitVectors(current.normalize(), target.clone().normalize()));
}

/** After aiming, roll `bone` about its own pointing direction so the line a -> b lies along `target`. */
function roll(bone: Bone, axisChild: Object3D, a: Object3D, b: Object3D, target: Vector3): void {
  const axis = axisChild.getWorldPosition(new Vector3()).sub(bone.getWorldPosition(new Vector3())).normalize();
  const current = b.getWorldPosition(new Vector3()).sub(a.getWorldPosition(new Vector3()));
  const cur = current.projectOnPlane(axis);
  const tgt = target.clone().projectOnPlane(axis);
  if (cur.lengthSq() < 1e-10 || tgt.lengthSq() < 1e-10) return;
  cur.normalize(); tgt.normalize();
  const angle = Math.atan2(axis.dot(new Vector3().crossVectors(cur, tgt)), cur.dot(tgt));
  rotateWorld(bone, _q.setFromAxisAngle(axis, angle));
}

function poseArm(rig: Rig, f: number[], side: Side): void {
  const get = (k: string) => rig.bones.get(`${side}${k}`);
  const end = (k: string): Object3D | undefined => get(k) ?? rig.tips.get(`${side}${k}`);
  const arm = get('Arm')!, fore = get('ForeArm')!, hand = get('Hand')!;
  const o = side === 'Left' ? 1 : 2;              // pose index of this side's shoulder
  const shoulder = posePoint(f, o), elbow = posePoint(f, o + 2), wristPose = posePoint(f, o + 4);
  const pts = handPoints(f, side);
  // The hand tracker places the wrist more precisely than the body tracker; keep the body's depth.
  const wrist = pts ? new Vector3(pts[0].x, pts[0].y, wristPose.z) : wristPose;

  aim(arm, fore, elbow.clone().sub(shoulder));
  aim(fore, hand, wrist.clone().sub(elbow));
  if (!pts) return;                                // hand not tracked: keep the rest hand shape

  const middle = get('HandMiddle1'), index = get('HandIndex1'), pinky = get('HandPinky1');
  if (middle) aim(hand, middle, pts[9].clone().sub(pts[0]));
  if (middle && index && pinky) roll(hand, middle, index, pinky, pts[17].clone().sub(pts[5]));

  for (const finger of FINGERS) {
    const base = FINGER_BASE[finger];
    for (let seg = 1; seg <= 3; seg++) {
      const bone = get(`Hand${finger}${seg}`), child = end(`Hand${finger}${seg + 1}`);
      if (!bone || !child) break;
      // Thumb bones start at its base joint (landmark 1); other fingers at the knuckle (5, 9, 13, 17).
      const from = base + seg - 1;
      aim(bone, child, pts[from + 1].clone().sub(pts[from]));
    }
  }
}

function poseHead(rig: Rig, f: number[]): void {
  if (!present(f, BLOCKS.face.start, BLOCKS.face.len)) return;
  const side = facePoint(f, 6).sub(facePoint(f, 5));                                     // right eye -> left eye
  const up = facePoint(f, 5).add(facePoint(f, 6)).multiplyScalar(0.5)
    .sub(facePoint(f, 1).add(facePoint(f, 2)).multiplyScalar(0.5));                      // lips -> eyes
  if (side.lengthSq() < 1e-8 || up.lengthSq() < 1e-8) return;
  side.normalize();
  const fwd = new Vector3().crossVectors(side, up).normalize();
  up.crossVectors(fwd, side).normalize();
  // In the rest pose the face looks at the camera: side = +x, up = +y, forward = +z, so the turn
  // from rest is just this basis.
  const turn = new Quaternion().setFromRotationMatrix(new Matrix4().makeBasis(side, up, fwd));
  rotateWorld(rig.bones.get('Head')!, new Quaternion().slerp(turn, HEAD_FOLLOW));
}

/** Pose the model for one feature frame. A frame with no body (all zeros) leaves the rest pose. */
export function applyFrame(rig: Rig, frame: number[]): void {
  rig.rest.forEach((q, bone) => bone.quaternion.copy(q));
  rig.root.updateMatrixWorld(true);
  if (!present(frame, BLOCKS.pose.start, BLOCKS.pose.len)) return;
  for (const side of SIDES) poseArm(rig, frame, side);
  poseHead(rig, frame);
}
