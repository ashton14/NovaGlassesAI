# Nova improvement plan

Order: 0 → 1A → 2B → 1B → 3 → 2A → 4. Each step ends with a build, the tests, and a test on the iPhone.

---

## 0. Fix: the live stream and the photo camera can't run together

**Found while planning.** Meta's docs say: *"Stream and Photo cannot use the camera at the same time,
so stop the stream before you start standalone photo capture."* Right now the app starts the photo
camera on connect and then also starts the live stream, so the live camera would fail once the paid
account is active.

**Change (`GlassesManager.swift`)**
- Live mode on: stop `camera.photo` before `camera.stream.start()`.
- Live mode off (idle timeout): stop the stream, then start `camera.photo` again.
- Fallback when there's no fresh frame but the stream is running: wait up to about 2 s for the next
  frame (`frameTap.nextFrame`) instead of asking `camera.photo` for a still.
- `isCameraReady` = photo started **or** stream streaming.

**Test:** unit test of the switching logic with a fake camera state; check on the device once the
paid account is active.

---

## 1. More accurate answers

### 1A. Send the camera's field of view (`fov_deg`)
The server already accepts `fov_deg`. Without it, the depth model has to guess the lens.

| Photo source | Where the FOV comes from |
|---|---|
| Phone photo (library / in-app camera) | Photo details (EXIF): `FocalLenIn35mmFilm` → horizontal FOV = 2·atan(36 / (2·f35)) |
| Glasses live frame | A fixed per-model value, measured once in 1B (stream frames are cropped to 9:16, so they're narrower than photos) |
| Glasses still photo | A separate fixed value (wider than the stream) |
| Unknown | Don't send it (the server guesses, as today) |

**Changes**
- New `CameraFOV.swift`: `fov(fromJPEG:)` using ImageIO (`CGImageSourceCopyPropertiesAtIndex`),
  plus constants for the glasses.
- `SpatialQuery` gets `fovDegrees: Double?`; `NovaModel.ask` fills it in for each source;
  `NovaServerClient.analyze(_:)` sends it.
- **Note:** `ImagePreparer` re-encodes the JPEG and drops the photo details, so read the FOV
  **before** resizing.

**Tests:** FOV from a sample JPEG with known EXIF; the request includes `fov_deg`; nothing is
sent when the FOV is unknown.

### 1B. Accuracy test (10 photos)
**You:** take about 10 photos with the iPhone camera (not screenshots) of things you've measured with a tape measure.
Mix distances (1–10 m) and sizes (door height, table width). Write the true values in a list like
`IMG_1234: door, 2.5 m away, 2.03 m tall`.

**Me:** a small script (outside the app) that sends each photo to `/analyze` with and without `fov_deg`
and prints a table: true value, Nova's answer, % error, time. The results show how much 1A helps
and what the server should fix next.

Once the paid account works, do the same with about 5 glasses frames to measure the glasses' stream FOV
(an object of known width at a known distance → FOV) and put that number into the constants from 1A.

---

## 2. More ways to start Nova

### 2A. "Hey Meta, start Nova" turns listening on
**You first:** the Developer Center steps (Voice Invocation on, new version on Beta). Already explained.

**Changes**
- `GlassesManager`: start `VoiceInvocationsStream` **at app launch** (it doesn't need a glasses
  session), not only after the glasses connect, so a cold launch from Meta is caught.
- `NovaModel.handleVoiceLaunch`: answer the invocation right away (`sendSuccess`), turn on
  "Listen for Nova" (`setWakeWord(true)`), chime, and say "Nova's listening."
  This replaces the old "Yes?" flow.
- If the microphone permission is missing, answer with a failure and say "Open Nova to allow the microphone."

**Test:** the MockDevice "voice launch app" tool in the Simulator, then on the glasses.

### 2B. Siri and the Action button (works on the free account)
- New `NovaIntents.swift` (App Intents):
  - **"Start Nova listening"**: turns the wake word on (opens the app in the background).
  - **"Ask Nova"**: takes a question as text and runs `ask()` → speaks the answer.
    Siri phrase: *"Ask Nova how far away is that door."*
- `AppShortcutsProvider` so they show up in Shortcuts and can be assigned to the **Action button**.
- Share the single `NovaModel` between the app and the intents (`AppDependencyManager`).

**Test:** run the intents in the Simulator through Shortcuts, then on the iPhone with Siri.

---

## 3. Tap to choose the object
When Nova can't find something (like the Ai4 sign), you tap it on the photo and Nova measures that.

**Changes**
- Result card photo: tapping it opens a full-screen view; tap or drag a box around the object.
- Convert the tap (or box) to a region in the image's own coordinates → `ROI(x, y, w, h)`
  (already exists in `NovaServerClient`) → send it again as `roi_json` with the same image and question.
- Show the new answer and speak it; draw the box on the thumbnail.
- If the server says "couldn't find", show the hint "Tap the object to measure it."

**Tests:** converting a tap to an ROI (aspect-fill math, image orientation); the request includes `roi_json`.

---

## 4. Server fixes (for the server-side Claude)
Hand-off notes. Nothing changes in the app.

1. **Answer what was asked first.** "How tall is the person" currently starts with the distance.
   For height, width or size questions, lead with that measurement in `answer`/`spoken_answer`.
2. **Missed large objects.** "the Ai4 sign" wasn't found, and neither was `target=sign`.
   Try: lowering the Grounding DINO box threshold for a retry, retrying with the last noun
   only ("sign"), and allowing boxes that fill most of the frame.
3. **Use `fov_deg`** if it isn't used yet, and say in `confidence_note` whether it was used.
4. **Return the box** that was measured (`bbox` in image pixels) so the app can draw it (helps step 3).

---

## Your to-dos
- [ ] Developer Center: Voice Invocation + new version on Beta (for 2A)
- [ ] 10 measured photos + list of true values (for 1B)
- [ ] Send section 4 to the server Claude
- [ ] When Apple says "Active": Xcode → Settings → Accounts → refresh
