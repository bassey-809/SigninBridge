# Manual test checklist

Tester: __________  Date: __________  Browser/version: __________  Laptop/webcam: __________
Mark each line ✅ pass, ❌ fail (write what happened) or ➖ not applicable. Record numbers, do not guess them.

## A. Setup
- [ ] Backend starts; http://localhost:8000/docs opens
- [ ] `npm run dev` starts; page opens at http://localhost:5173
- [ ] Header chip says "Server connected"
- [ ] With the backend stopped and the page reloaded, the app still loads with Hospital and Bank phrases (chip says "offline")

## B. Camera and landmarks (FR1, FR2, framing guide)
- [ ] One click on "Start camera" opens the camera after allowing permission
- [ ] Denying permission shows a clear message, no crash
- [ ] Detector loading message appears, then disappears
- [ ] Hand landmarks (yellow) follow both hands; arm lines (blue) follow arms
- [ ] "Signing detected" turns on when hands are raised to chest height and off when lowered
- [ ] Settings → hide landmarks removes the overlay
- [ ] Sitting too far away shows "Move back…" hint is replaced by a body-found hint when closer (and vice versa)
- [ ] Covering the camera / dim room shows "Too dark"
- [ ] Stop camera turns the camera light off
- [ ] Frame rate shown (fps): ______ (note laptop model)

## C. Data collection (phase 3)
- [ ] Record 1 sign: countdown, SIGN NOW, saved message, last recording preview plays
- [ ] Keeping hands down is rejected with a retry message
- [ ] Counter for that sign increases; file appears in `backend/data/dataset/<SIGN>/`
- [ ] With the backend stopped, samples are kept and "Download unsent samples" works
- [ ] "Use as the avatar animation" creates `backend/data/signs/<SIGN>.json`

## D. Recognition (phase 4), after training
- [ ] `python train.py` finishes and writes `reports/metrics.md`; test accuracy: ______ on ______ test samples
- [ ] Page loads the model (no "No trained model" banner)
- [ ] Each of the vocabulary signs, performed 10 times live: record correct / 10 in the table below
- [ ] High-confidence sign is shown as large text and spoken
- [ ] Low-confidence sign (or "Simulate 55%") opens the confirm card and **nothing is spoken until confirmed**
- [ ] "No, X" and "Something else" change the word
- [ ] Pausing ~1.5 s after the last sign commits the sentence to the conversation and speaks it
- [ ] "Speak now" and "Clear" work
- [ ] A new person / new clothes / different distance: accuracy ______ (write it down; expect it to be lower)

| Sign | Correct / 10 | Notes |
|---|---|---|
| | | |

## E. Speech/text → sign (phase 5)
- [ ] Typing "Please take this medicine twice a day" shows gloss `MEDICINE TAKE DAY TWO-TIMES`
- [ ] The avatar panel highlights each sign in turn and shows captions
- [ ] A name ("My name is Kwame") fingerspells K-W-A-M-E
- [ ] Signs with recorded motion are animated; signs without show a caption card
- [ ] Replay and Slow buttons work
- [ ] Microphone button (Chrome/Edge): spoken sentence appears and is sent
- [ ] Microphone denied or unsupported shows a clear message; typing still works

## F. Phrase packs, corrections, admin (phase 6)
- [ ] Hospital and Bank phrase buttons work in both columns (Staff → avatar; I say → spoken)
- [ ] Transcript "Replay" on a signed entry shows the captured motion on the avatar
- [ ] "Correct" changes the text; with consent OFF nothing is sent (check Network tab: no POST /api/corrections)
- [ ] With consent ON a correction appears in Admin → Corrections
- [ ] Admin: add/edit/delete a phrase and pack; changes appear on the main page after reload
- [ ] Admin: import/preview/delete a sign; promote and delete a correction
- [ ] With `SIGNBRIDGE_ADMIN_TOKEN` set, edits fail without the token and succeed with it

## G. Non-functional
**Speed** (use a stopwatch or screen recording; take 10 measurements and report the average and worst)
- [ ] Hands lowered after a sign → text visible: avg ______ s, worst ______ s (target < 2 s)
- [ ] Reply sent → avatar starts moving/captioning: avg ______ s, worst ______ s (target < 2 s)

**Privacy**
- [ ] DevTools → Network: during signing there are **no** requests carrying video (only model/WASM downloads at start)
- [ ] Reloading the page clears the conversation

**Accessibility**
- [ ] Whole page usable by keyboard only (Tab / Shift+Tab / Enter / Space / Esc in dialogs); focus ring always visible
- [ ] Text is large and high contrast; browser zoom 200% still usable
- [ ] Screen reader (NVDA/VoiceOver) announces new conversation entries and the confirm card

## H. Failure handling
- [ ] Unplug the camera while running: page shows an error or stops without freezing
- [ ] Backend killed while using Admin: clear error message
- [ ] A model trained with different feature size is refused with a clear message

Defects found:
1. 
2. 
