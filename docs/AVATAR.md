# Signing avatar

The avatar performs the hearing person's reply in sign language. It is a realistic 3D human driven by
motion recorded from real Deaf signers. The simple 2D figure is used when 3D is turned off in Settings
or the browser has no WebGL.

## 1. Where the motion comes from

`frontend/public/signs/` holds one recording for each sign the avatar can perform:
`index.json` lists the signs (loaded when the app starts, a few KB) and `motion/<GLOSS>.json` holds
one sign's recording, downloaded only when the avatar performs that sign (`withFrames` in
`frontend/src/lib/api.ts`), so phones do not download hundreds of signs they never play. A recording is 30 frames of the same 180 landmark numbers the recogniser reads (arms, both
hands with 21 points each, and face): numbers only, never video.

The recordings come from the training data (Kaggle Google ASL Signs, ASL Citizen and WLASL), built in
two stages:

1. `training/build_avatar_library.py` makes every recording right-hand dominant (left-handed
   recordings are mirrored), keeps the clean ones (dominant hand tracked in at least 60% of frames,
   body in all), fills short tracking gaps, and ranks them from most to least typical (the medoid
   first: the recording closest on average to all others). For signs where at least 40% of
   recordings show both hands, only two-handed recordings are compared.
2. `frontend/scripts/build-avatar-library.ts` runs the top 10 candidates through the recognition
   model and keeps the most typical one that the model recognises as the right sign with at least 90%
   confidence (core signs are checked the way the app reads them by default, with only the core
   signs allowed). If none reaches 90%, the best one is kept when it is still recognised as the
   right sign with at least 60% ("weak"); otherwise the sign gets no motion.

Result: all 265 signs have motion and are recognised as themselves: 250 at 90% or more, 15 "weak"
(ANIMAL, AWAKE, BESIDE, CAR, CHIN, FINGER, FLAG, HAVE, LIPS, LISTEN, MOUTH, NAP, SAY, WAKE, WINDOW).
All 25 core signs are recognised at 100%. The model was trained on the same data, so this checks the
labels and the clean-up; it does not prove the motion looks natural to a signer.

Typed English reaches these signs through the rules in `frontend/src/lib/gloss.ts` (e.g. "mother" →
MOM, "tired" → SLEEPY) or the AI translation, and plurals or verb forms fall back to the plain sign
when only that exists ("eyes" → EYE, "jumping" → JUMP).

Rebuild after training new signs:
```bash
cd training && python build_avatar_library.py
cd ../frontend && npx vite-node scripts/build-avatar-library.ts
```
Check the current library: `npx vite-node scripts/build-avatar-library.ts -- --check`.

Signs saved on the server (Collect page → "Use as the avatar animation") replace the built-in ones.

## 2. How the 3D human moves (`frontend/src/lib/retarget.ts`, `frontend/src/lib/motion.ts`)

**Cleaning the recording** (`motion.ts`, once per sign before it plays):
- a hand or the face the tracker lost for a few frames is filled in from the frames around the gap
  (at the start or end of a clip it is held for at most 4 frames);
- a small zero-phase Gaussian filter (σ = 1.1 frames) removes webcam jitter without delaying the motion;
- between recorded frames the pose follows a Catmull-Rom curve, so speed changes smoothly;
- between two signs the avatar moves straight from the end of one into the start of the next
  (280 ms, eased in and out) instead of dropping its arms between words.

**Posing the body** (`retarget.ts`, every frame, starting from the rest pose):
- *Arms are solved like real arms (two-bone IK).* The wrist goes in the tracked direction from the
  shoulder, at the tracked fraction of full arm length (30–97%, so the elbow never locks straight).
  The elbow comes from the law of cosines and points where the tracked elbow points, steered towards
  a natural direction (down, out to the side, slightly back), so it never flips inwards.
- *Hands stay out of the body.* A target inside the chest (a rounded shape in front of the chest
  bone) or the head is pushed to its surface.
- *Human joint ranges.* The wrist bends at most 80° from the forearm. Finger joints bend towards the
  palm only within real ranges (knuckle −20° to 90° with ±25° spread; middle joint −5° to 110°; end
  joint −10° to 80°; no sideways bend past the knuckle). A tightly curled finger that tracks as bent
  past 180° counts as fully curled, not straight. The thumb is not limited.
- The hand's roll comes from the line across the knuckles, and the head follows the eyes and lips.
  Joints then ease towards each new pose (time constant 60 ms).

Tracked depth is the weakest part of the data: body depth is scaled by 0.35 and capped, and the head
follows the face at 60%. Unit tests: `src/lib/retarget.test.ts`, `src/lib/motion.test.ts`.

## 2b. Looking alive (`frontend/src/lib/avatarLife.ts`)

- **Facial grammar.** WH-questions (WHERE, WHAT, WHO, WHY, HOW, WHEN, WHICH) lower the eyebrows and
  narrow the eyes for the whole question; yes/no questions raise the eyebrows. Some signs carry their
  own expression: PAIN, SICK and SORRY look concerned, HELLO and THANK-YOU smile. The question type
  comes from the reply's question mark and its signs.
- **Blinking** every 2–6 seconds at a random interval, **breathing** (a small chest movement about 15
  times a minute), a slow **head sway** while idle, and small **glances** away and back.
- Uses the model's 52 ARKit facial blend shapes. The scene is drawn at up to 40 frames per second.
- Not yet: mouthing English words while signing (the model has mouth shapes for it), and shoulder
  and body movement for role shift. The expressions follow basic, documented ASL rules and should be
  reviewed by a Deaf signer.

## 3. The 3D model

`frontend/public/avatar/avatar.glb` is the MakeHuman (MPFB) character from the open-source TalkingHead
project (https://github.com/met4citizen/TalkingHead), released under **CC0** (public domain). It was
compressed from 37 MB to 3 MB (textures resized to 1024 px WebP, geometry meshopt-compressed):

```bash
npx @gltf-transform/cli optimize mpfb.glb avatar.glb --compress meshopt --texture-compress webp --texture-size 1024 --simplify false
```

At run time the printed T-shirt texture is replaced by a plain navy colour. The 3D code (three.js) is
loaded only when the avatar is shown, as a separate file.

To use another model: export a humanoid as `.glb` with a Mixamo-style skeleton (bone names such as
`LeftArm`, `LeftForeArm`, `LeftHand`, `LeftHandIndex1` to `LeftHandIndex3`, with or without the
`mixamorig` prefix), facing the camera, and save it as `avatar.glb`. Fingertip end bones are optional.

## 4. Limits

- 265 signs have motion. Other words show a caption card or are fingerspelled; letters have no motion.
- Signs are joined by a straight eased movement; real signers also change how each sign starts and
  ends depending on its neighbours. Facial grammar covers question eyebrows and a few sign
  expressions only (section 2b).
- Motion comes from ordinary webcam tracking, not motion capture, so it will never look exactly like
  a person: the joint limits and smoothing remove the worst errors, not all of them.
- Each sign is one person's recording, so its speed and size are that person's.
- The motions should be reviewed by a fluent Deaf signer before real use.
