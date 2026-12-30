import { useEffect, useRef, useState } from 'react';
import {
  ACESFilmicToneMapping, Box3, Color, DirectionalLight, Euler, HemisphereLight, PerspectiveCamera, PMREMGenerator, Quaternion,
  Scene, SRGBColorSpace, Vector3, WebGLRenderer,
  type Bone, type Material, type Mesh, type MeshStandardMaterial, type Object3D,
} from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { MeshoptDecoder } from 'three/examples/jsm/libs/meshopt_decoder.module.js';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';
import {
  blinkAmount, breathAngle, easeWeights, expressionFor, glance, idleSway, nextBlinkDelay, type SentenceType, type Weights,
} from '../lib/avatarLife';
import { REST_FRAME } from '../lib/features';
import { applyFrame, buildRig, type Rig } from '../lib/retarget';
import { AvatarCanvas } from './AvatarCanvas';

export const AVATAR_MODEL_URL = `${import.meta.env.BASE_URL}avatar/avatar.glb`;
/** Joints ease towards each new pose with this time constant (seconds): no jumps, little lag. */
const EASE_S = 0.06;
/** Clothing colour: a plain top instead of the model's printed T-shirt. */
const TOP_COLOUR = '#2c4a6e';
/** Facial expressions change with this time constant (seconds); a blink is applied directly. */
const FACE_S = 0.12;
/** Frames per second the scene is drawn at (enough for smooth motion, kind to laptop batteries). */
const MAX_FPS = 40;

interface Props {
  frame: number[] | null;
  label: string;
  /** The sign being performed (for its facial expression); null between signs. */
  gloss?: string | null;
  /** Question type of the whole reply, for the eyebrow grammar held across it. */
  sentence?: SentenceType;
  /** Called if WebGL or the model is not available; the panel then shows the simple 2D avatar. */
  onError: (reason: string) => void;
}

interface Stage {
  renderer: WebGLRenderer; scene: Scene; camera: PerspectiveCamera; rig: Rig | null;
  current: Map<Bone, Quaternion>;   // pose on screen
  target: Map<Bone, Quaternion>;    // pose of the latest frame
  raf: number; last: number; drawn: number;
  morphMeshes: Mesh[];               // meshes with facial blend shapes (face, eyebrows, lashes, teeth)
  face: Weights;                      // facial weights on screen
  clock: number;                      // seconds since start
  blinkStart: number; nextBlink: number;
  gaze: Weights; nextGlance: number;
  idle: number;                       // 0 while signing, rises to 1 when idle (for the head sway)
}

/**
 * Realistic 3D avatar: a rigged human posed from the same landmark frames as the 2D figure
 * (see lib/retarget.ts). Shows the 2D figure until the model has loaded. Loaded on demand, so the
 * 3D library is only downloaded when this is shown.
 */
export default function Avatar3D({ frame, label, onError, gloss = null, sentence = null }: Props) {
  const box = useRef<HTMLDivElement>(null);
  const stage = useRef<Stage | null>(null);
  const frameRef = useRef(frame);
  const faceRef = useRef({ gloss, sentence });
  const [ready, setReady] = useState(false);
  frameRef.current = frame;
  faceRef.current = { gloss, sentence };

  /** Work out the pose for the current frame, then ease the model towards it. */
  const draw = () => {
    const s = stage.current;
    if (!s?.rig) return;
    const rig = s.rig;
    applyFrame(rig, frameRef.current ?? REST_FRAME);
    rig.rest.forEach((_, bone) => {
      s.target.set(bone, bone.quaternion.clone());
      if (!s.current.has(bone)) s.current.set(bone, bone.quaternion.clone());
      bone.quaternion.copy(s.current.get(bone)!);
    });
  };

  /** Runs every animation frame while shown: eases the pose, then adds breathing, sway, blinks and the face. */
  const tick = (now: number) => {
    const s = stage.current;
    if (!s?.rig) return;
    s.raf = requestAnimationFrame(tick);
    if (now - s.drawn < 1000 / MAX_FPS) return;
    s.drawn = now;
    const dt = Math.min(0.1, Math.max(0, (now - s.last) / 1000));
    s.last = now;
    s.clock += dt;
    const t = s.clock;
    const k = 1 - Math.exp(-dt / EASE_S);
    s.target.forEach((goal, bone) => {
      const q = s.current.get(bone)!;
      q.slerp(goal, k);
      bone.quaternion.copy(q);
    });
    addLife(s, t, dt, frameRef.current !== null);
    applyFace(s, t, dt, faceRef.current.gloss, faceRef.current.sentence);
    s.rig.root.updateMatrixWorld(true);
    s.renderer.render(s.scene, s.camera);
  };

  useEffect(() => {
    const el = box.current;
    if (!el) return;
    let renderer: WebGLRenderer;
    try {
      renderer = new WebGLRenderer({ antialias: true, powerPreference: 'low-power' });
    } catch {
      onError('WebGL is not available in this browser');
      return;
    }
    renderer.outputColorSpace = SRGBColorSpace;
    renderer.toneMapping = ACESFilmicToneMapping;        // film-like highlights instead of flat, plastic colours
    renderer.toneMappingExposure = 0.82;
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.domElement.setAttribute('aria-hidden', 'true');
    renderer.domElement.className = 'absolute inset-0 h-full w-full';
    el.appendChild(renderer.domElement);

    const scene = new Scene();
    scene.background = new Color('#e9edf1');
    // Soft light from a virtual room (reflections on skin and eyes), plus a warm key, a cool fill and a rim light.
    const pmrem = new PMREMGenerator(renderer);
    scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
    scene.environmentIntensity = 0.35;
    pmrem.dispose();
    scene.add(new HemisphereLight(0xfff6ee, 0x7d8794, 0.8));
    const key = new DirectionalLight(0xfff1e2, 2.2);
    key.position.set(1.6, 2.4, 3);
    scene.add(key);
    const fill = new DirectionalLight(0xdce7f5, 0.7);
    fill.position.set(-2.2, 1, 1.8);
    scene.add(fill);
    const rim = new DirectionalLight(0xffffff, 1.1);
    rim.position.set(-0.5, 2, -3);
    scene.add(rim);
    const camera = new PerspectiveCamera(26, 1, 0.01, 50);
    const s: Stage = {
      renderer, scene, camera, rig: null, current: new Map(), target: new Map(), raf: 0, last: 0, drawn: 0,
      morphMeshes: [], face: {}, clock: 0, blinkStart: -1, nextBlink: nextBlinkDelay(), gaze: {}, nextGlance: 1.5, idle: 1,
    };
    stage.current = s;

    const resize = () => {
      const w = el.clientWidth;
      if (!w) return;
      renderer.setSize(w, w, false);
      draw();
    };
    const observer = new ResizeObserver(resize);
    observer.observe(el);

    let cancelled = false;
    new GLTFLoader().setMeshoptDecoder(MeshoptDecoder).load(AVATAR_MODEL_URL, (gltf) => {
      if (cancelled) return;
      const model = gltf.scene;
      scene.add(model);
      model.updateMatrixWorld(true);
      const rig = buildRig(model);
      if (!rig) { onError('The 3D model has no compatible skeleton'); return; }
      // The retargeting expects the model to face the camera (its left arm towards +x).
      const left = rig.bones.get('LeftArm')!.getWorldPosition(new Vector3());
      const right = rig.bones.get('RightArm')!.getWorldPosition(new Vector3());
      if (left.x < right.x) { model.rotation.y += Math.PI; model.updateMatrixWorld(true); }
      model.traverse((o) => {
        const mesh = o as Mesh;
        if (!mesh.isMesh) return;
        mesh.frustumCulled = false;                    // skinned arms move outside the rest bounds
        if (mesh.morphTargetDictionary && mesh.morphTargetInfluences) s.morphMeshes.push(mesh);
        const mat = mesh.material as MeshStandardMaterial;
        if (/body|high-poly/i.test(mat?.name ?? '') && 'roughness' in mat) {
          mat.roughness = 0.62;                        // skin: soft sheen, not plastic or chalk
          mat.envMapIntensity = 0.6;
        }
        if (/casualsuit|outfit_top/i.test(mat?.name ?? '') && mat.map) {
          mat.map.dispose();
          mat.map = null;                              // drop the printed logo, keep the fabric's normal map
          mat.color.set(TOP_COLOUR);
          mat.needsUpdate = true;
        }
      });
      s.rig = rig;
      frameUpperBody(camera, model, rig);
      resize();
      s.last = s.drawn = performance.now();
      s.raf = requestAnimationFrame(tick);
      setReady(true);
    }, undefined, () => { if (!cancelled) onError('The 3D model could not be loaded'); });

    return () => {
      cancelled = true;
      cancelAnimationFrame(s.raf);
      observer.disconnect();
      scene.traverse((o) => {
        const mesh = o as Mesh;
        mesh.geometry?.dispose();
        const mats = (Array.isArray(mesh.material) ? mesh.material : mesh.material ? [mesh.material] : []) as Material[];
        mats.forEach((m) => {
          Object.values(m).forEach((v) => { if (v && typeof v === 'object' && 'isTexture' in v) (v as { dispose: () => void }).dispose(); });
          m.dispose();
        });
      });
      renderer.dispose();
      renderer.domElement.remove();
      stage.current = null;
    };
  }, []); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(draw, [frame, ready]); // eslint-disable-line react-hooks/exhaustive-deps

  return (
    <div className="relative">
      <div ref={box} role="img" aria-label={label} className={`relative aspect-square w-full overflow-hidden rounded border border-line ${ready ? '' : 'invisible absolute inset-0'}`} />
      {!ready && (
        <div className="relative">
          <AvatarCanvas frame={frame} label={label} />
          <p role="status" className="absolute left-2 top-2 rounded-sm bg-white/90 px-2 py-0.5 text-xs text-muted ring-1 ring-line">Loading 3D avatar…</p>
        </div>
      )}
    </div>
  );
}

const BREATH_BONES = ['Spine1', 'Spine2'];
const tmpQ = new Quaternion();
const tmpE = new Euler();

/** Breathing (always) and a slow head sway while idle, added on top of the pose. */
function addLife(s: Stage, t: number, dt: number, signing: boolean): void {
  const rig = s.rig!;
  const breath = breathAngle(t);
  for (const name of BREATH_BONES) {
    const bone = rig.bones.get(name);
    if (bone) bone.quaternion.multiply(tmpQ.setFromEuler(tmpE.set(-breath, 0, 0)));
  }
  s.idle += ((signing ? 0 : 1) - s.idle) * (1 - Math.exp(-dt / 0.6));
  const neck = rig.bones.get('Neck') ?? rig.bones.get('Head');
  if (neck && s.idle > 0.01) {
    const sway = idleSway(t);
    neck.quaternion.multiply(tmpQ.setFromEuler(tmpE.set(sway.pitch * s.idle, sway.yaw * s.idle, sway.roll * s.idle)));
  }
}

/** Facial expression for the current sign, natural blinks and small glances, eased onto the blend shapes. */
function applyFace(s: Stage, t: number, dt: number, gloss: string | null, sentence: SentenceType): void {
  if (s.morphMeshes.length === 0) return;
  if (t >= s.nextBlink) { s.blinkStart = t; s.nextBlink = t + nextBlinkDelay(); }
  if (t >= s.nextGlance) {
    // Mostly look at the viewer; now and then a small glance away and back, as people do.
    s.gaze = Math.random() < 0.6 ? {} : glance((Math.random() - 0.5) * 0.5, (Math.random() - 0.5) * 0.3);
    s.nextGlance = t + 1.2 + Math.random() * 2.8;
  }
  s.face = easeWeights(s.face, { ...expressionFor(gloss, sentence), ...s.gaze }, dt, FACE_S);
  const blink = blinkAmount(t - s.blinkStart);
  const weights: Weights = { ...s.face };
  weights.eyeBlinkLeft = Math.max(weights.eyeBlinkLeft ?? 0, blink);
  weights.eyeBlinkRight = Math.max(weights.eyeBlinkRight ?? 0, blink);
  for (const mesh of s.morphMeshes) {
    const dict = mesh.morphTargetDictionary!, inf = mesh.morphTargetInfluences!;
    inf.fill(0);
    for (const [name, v] of Object.entries(weights)) {
      const i = dict[name];
      if (i !== undefined) inf[i] = Math.min(1, Math.max(0, v));
    }
  }
}

/** Point the camera at the upper body (head to waist), the usual framing for a sign interpreter. */
function frameUpperBody(camera: PerspectiveCamera, model: Object3D, rig: Rig): void {
  const pos = (k: string) => rig.bones.get(k)?.getWorldPosition(new Vector3());
  const head = pos('Head')!;
  const hips = pos('Hips') ?? new Box3().setFromObject(model).getCenter(new Vector3());
  // Top of the head (or hair): the end bone if the model has one, otherwise the model's highest point.
  const top = pos('HeadTop_End') ?? new Vector3(0, new Box3().setFromObject(model).max.y, 0);
  const bottom = hips.y + (head.y - hips.y) * 0.05;
  const height = (top.y - bottom) * 1.15;
  const centre = new Vector3(head.x, (top.y + bottom) / 2, head.z);
  const distance = height / 2 / Math.tan((camera.fov * Math.PI) / 360);
  camera.position.set(centre.x, centre.y, centre.z + distance);
  camera.near = distance / 20;
  camera.far = distance * 10;
  camera.lookAt(centre);
  camera.updateProjectionMatrix();
}
