import { useEffect, useRef, useState } from 'react';
import {
  Box3, Color, DirectionalLight, HemisphereLight, PerspectiveCamera, Quaternion, Scene, SRGBColorSpace, Vector3, WebGLRenderer,
  type Bone, type Material, type Mesh, type MeshStandardMaterial, type Object3D,
} from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { MeshoptDecoder } from 'three/examples/jsm/libs/meshopt_decoder.module.js';
import { REST_FRAME } from '../lib/features';
import { applyFrame, buildRig, type Rig } from '../lib/retarget';
import { AvatarCanvas } from './AvatarCanvas';

export const AVATAR_MODEL_URL = `${import.meta.env.BASE_URL}avatar/avatar.glb`;
/** Joints ease towards each new pose with this time constant (seconds): no jumps, little lag. */
const EASE_S = 0.06;
/** Clothing colour: a plain top instead of the model's printed T-shirt. */
const TOP_COLOUR = '#2c4a6e';

interface Props {
  frame: number[] | null;
  label: string;
  /** Called if WebGL or the model is not available; the panel then shows the simple 2D avatar. */
  onError: (reason: string) => void;
}

interface Stage {
  renderer: WebGLRenderer; scene: Scene; camera: PerspectiveCamera; rig: Rig | null;
  current: Map<Bone, Quaternion>;   // pose on screen
  target: Map<Bone, Quaternion>;    // pose of the latest frame
  raf: number; last: number;
}

/**
 * Realistic 3D avatar: a rigged human posed from the same landmark frames as the 2D figure
 * (see lib/retarget.ts). Shows the 2D figure until the model has loaded. Loaded on demand, so the
 * 3D library is only downloaded when this is shown.
 */
export default function Avatar3D({ frame, label, onError }: Props) {
  const box = useRef<HTMLDivElement>(null);
  const stage = useRef<Stage | null>(null);
  const frameRef = useRef(frame);
  const [ready, setReady] = useState(false);
  frameRef.current = frame;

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
    if (!s.raf) { s.last = performance.now(); s.raf = requestAnimationFrame(tick); }
  };

  const tick = (now: number) => {
    const s = stage.current;
    if (!s?.rig) return;
    const dt = Math.min(0.1, Math.max(0, (now - s.last) / 1000));
    s.last = now;
    const k = 1 - Math.exp(-dt / EASE_S);
    let left = 0;
    s.target.forEach((goal, bone) => {
      const q = s.current.get(bone)!;
      q.slerp(goal, k);
      left = Math.max(left, q.angleTo(goal));
      bone.quaternion.copy(q);
    });
    s.rig.root.updateMatrixWorld(true);
    s.renderer.render(s.scene, s.camera);
    s.raf = left > 1e-3 ? requestAnimationFrame(tick) : 0;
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
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.domElement.setAttribute('aria-hidden', 'true');
    renderer.domElement.className = 'absolute inset-0 h-full w-full';
    el.appendChild(renderer.domElement);

    const scene = new Scene();
    scene.background = new Color('#eef1f4');
    scene.add(new HemisphereLight(0xffffff, 0x8a96a3, 1.9));
    const key = new DirectionalLight(0xffffff, 2.4);
    key.position.set(1.5, 2.5, 3);
    scene.add(key);
    const fill = new DirectionalLight(0xdfe8f2, 0.9);
    fill.position.set(-2, 1, 1.5);
    scene.add(fill);
    const camera = new PerspectiveCamera(26, 1, 0.01, 50);
    const s: Stage = { renderer, scene, camera, rig: null, current: new Map(), target: new Map(), raf: 0, last: 0 };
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
        const mat = mesh.material as MeshStandardMaterial;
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
