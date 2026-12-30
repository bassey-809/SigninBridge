# Continuous signing and signs → English sentences

Two additions that let a signer sign several words in a row and see one English sentence:

1. **Continuous signing** (`frontend/src/lib/continuous.ts`): no need to lower the hands between signs.
2. **Signs → sentence** (`frontend/src/lib/sentence.ts`, `backend/app/sentence.py`): the recognised
   signs, in ASL order, become English (`PAIN WHERE` → "Where is the pain?").

## 1. Continuous signing

### The problem
The model was trained on single, isolated signs (one 30-frame window = one sign). Before, the app found
a sign's end when the hands went down for 10 frames. If a signer went straight from HELLO to NAME to WHAT
without lowering the hands, the whole run reached the model as one blurred "sign" and came out as one
(usually wrong) word.

### How it works now
When the hands go down (or after 10 s), the run of frames is split into signs:

1. List every possible piece of the run: start and end every 3 frames, 15–45 frames long (0.5–1.5 s).
2. Classify all pieces in **one batch** with the same model.
3. Choose the way of cutting the run into pieces that the model is most confident about, as a whole
   (dynamic programming, like splitting a sentence written without spaces into words). Short stretches
   between signs (the hands travelling, up to 6 frames) may be skipped.
4. Each chosen piece goes through the usual path: confidence check, confirm-before-speak, transcript.

Runs of up to 36 frames (1.2 s) are read as one sign, exactly as before. Turn the feature off in
Settings → Continuous signing to get the old behaviour.

### Measured result
`frontend/scripts/eval-continuous.ts` builds sentences of 1–4 signs from **recordings of 15 signers the
model never saw** in training. Each sign gets a random speed (0.6–1.3 s), and consecutive signs are joined
by a 2–8 frame hand movement with **no pause**. Half the signers were used to tune the settings above.
The numbers below are from 400 sentences made from the other half.

| | Words right¹ | Whole sentence right | 1 sign | 2 signs | 3 signs | 4 signs |
|---|---|---|---|---|---|---|
| Before (a pause is needed) | 41.5% | 21.8% | 83% | 3% | 1% | 0% |
| **After (continuous)** | **75.0%** | **50.2%** | 83% | 59% | 40% | 19% |

¹ 1 − (word edit distance / number of signed words), so missing, extra and wrong words all count.

Single signs are unaffected (83% both ways).

**Limits.** Stitched recordings are easier than real continuous signing: in real signing, each sign is
shaped by its neighbours (co-articulation) and transitions are smoother, so live accuracy will be lower
than the table. Long sentences are still hard (4 signs: 19% exactly right). Recording a few real
continuous sentences and adding them to `eval-continuous.ts` would give a fairer number.

**Speed.** Measured on a server CPU (tfjs-node): a 2 s run takes 0.3 s to decode, a 4 s run 0.6 s and
the 10 s maximum 1.6 s. The words appear when the hands come down. WebGL in a browser is usually faster.

To re-run the measurement (needs a model trained without the held-out signers, see `docs/MODEL_KAGGLE_ASL.md`):
```bash
cd frontend
npx vite-node scripts/eval-continuous.ts -- <tfjs model dir> <folder of held-out sample JSONs>
```
(Optionally set `TFJS_NODE=<path to @tensorflow/tfjs-node>` to make it about 10× faster.)

## 2. Signs → English sentence

ASL grammar differs from English: question words often come last, and words like "is", "the" and "I am"
are not signed. So joining the words (`pain where`) reads badly. There are two ways to word the sentence:

| | Offline rules (default) | AI sentences (optional) |
|---|---|---|
| Where | In the browser (`lib/sentence.ts`) | Backend `POST /api/sentence` → Gemini (`gemini-flash-latest`) or Claude (`claude-opus-5-6`) |
| Cost / speed | Free, instant | Gemini free tier or a few tokens per sentence; about 1–3 s |
| Coverage | The hospital/bank starter vocabulary | Any combination, including new signs |
| Data sent | Nothing | Only the sign words, e.g. `["PAIN","WHERE"]` |

Examples of the rules (all are unit tests in `sentence.test.ts`):

| Signs | English |
|---|---|
| HELLO NAME WHAT | Hello. What is your name? |
| NAME FS-A FS-N FS-N | My name is Ann. |
| NO UNDERSTAND | I don't understand. |
| SICK DOCTOR WHERE | I am sick. Where is the doctor? |
| HELP PLEASE | I need help, please. |
| MEDICINE WHAT | What medicine? |

The transcript always shows the signs under the sentence ("Signs: PAIN WHERE", with an "AI-worded" tag), so a
wrong wording can be spotted and corrected.

### Turning on AI sentences
1. Give the backend one AI key and restart it:
   - Gemini: create a key at Google AI Studio (https://aistudio.google.com/apikey) and set `GEMINI_API_KEY`.
   - Claude:
     ```bash
     ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
     ```
2. `GET /api/health` now reports `"aiSentences": true` and `"aiProvider": "Gemini"` (or `"Claude"`).
3. In the app: Settings → AI sentences.

If the server has no credentials, is offline or the call fails, the app uses the offline rules, so the
conversation never stops. Settings on the server:

- `SIGNBRIDGE_LLM_PROVIDER`: `auto` (default: Claude if Anthropic credentials exist, otherwise Gemini if
  `GEMINI_API_KEY` or `GOOGLE_API_KEY` is set), `gemini`, `anthropic` or `off`.
- `SIGNBRIDGE_GEMINI_MODEL`: Gemini model id (default `gemini-flash-latest`). If Google retires the id, the
  server picks the newest stable Flash model from Google's model list.
- `SIGNBRIDGE_LLM_MODEL`: Claude model id (default `claude-opus-5-6`). That model needs an Anthropic organization
  with 30-day data retention. Under zero data retention, use `claude-opus-5-5`.
- `SIGNBRIDGE_LLM=off`: disable the feature even when credentials exist.

For Claude, the request asks for low effort (a short, simple task) and enables Anthropic's server-side fallback. If
the model declines a request, the API retries it on a fallback model, and if that also fails the app
uses the offline rules. The prompt tells the model to use only the meaning in the signs and add no facts.


## Staff replies: English → signs with AI

With **Settings → AI wording and translation** on and an AI key on the server, a staff reply is
translated by `POST /api/gloss` (`backend/app/sentence.py`, `GLOSS_PROMPT`) instead of the built-in
rules (`translateStaff` in `frontend/src/lib/gloss.ts`).

- The browser sends the reply text and two lists: the signs the avatar performs with recorded motion,
  and the other signs the app knows (shown as word cards). The AI must use only these, choosing a
  listed sign with the same meaning for other words ("physician" → DOCTOR, "cash" → MONEY), and
  marks names with `#` so they are fingerspelled.
- The server checks the answer: any word that is not in the lists is fingerspelled, never shown as a
  sign, so the avatar cannot perform an invented sign.
- A reply that matches a phrase-pack phrase always uses the phrase's reviewed gloss, without the AI.
- If the AI is off, unavailable, slow (8 s) or fails, the built-in rules are used. The conversation
  marks AI translations with an "AI-translated" tag.
- Privacy: the reply text goes to the AI provider. Staff should not type patient names or details.
- The output has not been reviewed by a Deaf signer; treat it as a prototype.
