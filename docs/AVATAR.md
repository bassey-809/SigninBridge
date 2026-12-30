# Signing avatar

The avatar performs the hearing person's reply in sign language. It is a realistic 3D human driven by
motion recorded from real Deaf signers. The simple 2D figure is used when 3D is turned off in Settings
or the browser has no WebGL.

## 1. Where the motion comes from

`frontend/public/signs/library.json` holds one recording for each of the 23 signs the recogniser
knows. A recording is 30 frames of the same 180 landmark numbers the recogniser reads (arms, both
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
   confidence.

Result: all 23 signs are recognised as themselves (97–100%). The model was trained on the same data,
so this checks the labels and the clean-up; it does not prove the motion looks natural to a signer.

Rebuild after training new signs:
```bash
cd training && python build_avatar_library.py
cd ../frontend && npx vite-node scripts/build-avatar-library.ts
```
Check the current library: `npx vite-node scripts/build-avatar-library.ts -- --check`.

Signs saved on the server (Collect page → "Use as the avatar animation") replace the built-in ones.

## 2. How the 3D human moves (`frontend/src/lib/retarget.ts`)

Every frame starts from the model's rest pose. Each bone is then turned, parent first, so it points
the same way as the matching segment between two tracked points: upper arm = shoulder → elbow,
forearm = elbow → wrist, and three segments per finger. The hand's roll comes from the line across
the knuckles (index → little finger), and the head follows the eyes and lips. Only directions are
used, so the model keeps its own proportions. Joints ease towards each new pose (time constant 60 ms),
which removes jumps between signs and tracking jitter.

Tracked depth is the weakest part of the data: body depth is scaled by 0.35 and capped, and the head
follows the face at 60%. Unit tests: `src/lib/retarget.test.ts`.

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

- 23 signs have motion. Other words show a caption card or are fingerspelled; letters have no motion.
- Signs are joined one after another; real signing blends them. Facial grammar covers question
  eyebrows and a few sign expressions only (section 2b).
- Each sign is one person's recording, so its speed and size are that person's.
- The motions should be reviewed by a fluent Deaf signer before real use.
