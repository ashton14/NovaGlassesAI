# NovaGlassesAI Server

FastAPI backend for the Ray-Ban Meta iOS companion app. It takes a photo and a prompt, runs monocular metric depth estimation with **Depth Anything 3** (`depth-anything/DA3METRIC-LARGE`), and returns a short answer about distance and size that works when read aloud.

## Setup

```bash
cd backend
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements-ml.txt                    # torch + depth-anything-3 (install a CUDA torch build first if you have a GPU)
cp .env.example .env
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

If you have no GPU, or just want to work on the API itself, install `requirements-dev.txt` and run with `NOVA_DEPTH_BACKEND=mock`. The mock returns a constant depth.

Tests (they use the mock, so no model download is needed):

```bash
pip install -r requirements-dev.txt && pytest
```

## Deploy to the cloud (Modal)

The server runs on a serverless GPU on [Modal](https://modal.com). It scales to zero when idle, so you pay only for the seconds it is actually working, and it gives you a fixed HTTPS URL for the iOS app.

```bash
cd backend
pip install modal
modal setup                                                        # once: opens a browser to log in
modal secret create nova-api-key NOVA_API_KEY=<long-random-string> # the key the iOS app will send
modal run modal_app.py::download_model                             # optional: cache the model weights now
modal deploy modal_app.py                                          # prints https://<you>--nova-glasses-server-fastapi-app.modal.run
```

Generate a key with `python -c "import secrets; print(secrets.token_urlsafe(32))"`.

The iOS app calls the printed URL and sends the key as a header on every `/analyze` request:
```
Authorization: Bearer <key>        (or  X-API-Key: <key>)
```
`/health` stays open, so you can check the deployment without the key:
```bash
curl https://<your-url>/health
curl -H "Authorization: Bearer <key>" -F image=@photo.jpg https://<your-url>/analyze
```

**What to expect:**
- **First request after a quiet period:** about 5–10 s while a GPU container starts. Modal restores a memory snapshot taken after the models loaded and warmed up, instead of loading them again. The first cold start after each `modal deploy` takes about 30 s, because that's when the snapshot is taken.
- **Later requests:** about 1 s. The container stays warm for 3 minutes after the last request; each new request restarts that timer.
- **Cost:** roughly $0.80/hr on an L4, billed only while a container is running, so light personal use usually fits inside Modal's free monthly credit. Check current prices on Modal's pricing page.
- **Logs and usage:** `modal app logs nova-glasses-server`, or the Modal dashboard.

**Tuning:** these environment variables are read at deploy time.
- `NOVA_MODAL_GPU=T4`: cheaper. If DA3 errors on it, go back to L4.
- `NOVA_MODAL_IDLE_SECS=60`: keeps the container warm for 1 minute instead of 3. Lower idle cost, but more cold starts.

Redeploy after any code change with `modal deploy modal_app.py`.

To check the server's code on the GPU without the API key, run `modal run modal_app.py::Server.check`. It starts a temporary copy of the app in its own container, so it tests your local code, not the deployed app; to check the deployed app, call its `/health` URL.
To check the model on the GPU without the API key, run `modal run modal_app.py::selftest`. It loads the model and analyzes a sample photo.
To list any packages Depth Anything 3 needs that are missing from the image, run `modal run modal_app.py::check_install` (CPU only).


## API

### `GET /health`
```json
{"status": "ok", "depth_model": "depth-anything/DA3METRIC-LARGE", "device": "cuda", "detectors_enabled": []}
```
If the model fails to load, `status` is `"degraded"` and an `error` field is added. In that state `/analyze` returns 503.

### `POST /analyze` (multipart/form-data)
| field      | type   | notes |
|------------|--------|-------|
| `image`    | file   | JPEG or PNG. The format is sniffed from the bytes, and EXIF orientation is applied. |
| `prompt`   | string | Optional. Mentioning meters or centimeters switches the answer to metric units. With a detector enabled, words in the prompt select the object. |
| `fov_deg`  | float  | Optional horizontal field of view of the photo as uploaded, used exactly as sent. Without it the server uses `NOVA_DEFAULT_HFOV_DEG` across the photo's short side: as-is for portrait, widened to match for landscape (72° portrait is 88.2° landscape). An empty string is treated as not sent. |
| `roi_json` | string | Optional `{"x":..,"y":..,"w":..,"h":..}` with a top-left origin. Values are normalized 0–1, or pixels if any value is above 1 or `"units":"px"` is given. |
| `target`   | string | Optional object to measure, e.g. `red chair`. Without it, the object is taken from the prompt. |

```bash
curl -F image=@photo.jpg -F prompt="How far is that?" http://localhost:8000/analyze
curl -F image=@photo.jpg -F fov_deg=90 -F 'roi_json={"x":0.4,"y":0.4,"w":0.2,"h":0.2}' http://localhost:8000/analyze
```

### `POST /analyze/json`
This is the same endpoint with a JSON body: `{"image_base64": "...", "prompt": "...", "fov_deg": 90, "roi": {...}}`. A `data:image/...;base64,` prefix is accepted.

```bash
echo "{\"image_base64\": \"$(base64 -w0 photo.jpg)\"}" | curl -H 'Content-Type: application/json' -d @- http://localhost:8000/analyze/json
```

### Response
```json
{
  "answer": "The person is about 5.5 feet tall. It's about 19 feet away.",
  "spoken_answer": "The person is about five and a half feet tall. It's about nineteen feet away.",
  "distance_meters": 5.79,
  "distance_feet": 19.0,
  "estimated_dimensions_meters": {"width": 0.6, "height": 1.68, "depth": null},
  "confidence_note": "Single-image metric depth estimate, measured on an object mask from IDEA-Research/grounding-dino-base + facebook/sam2.1-hiera-small. Field of view 72 deg assumed (calibrated default; no fov_deg sent).",
  "measured": "detection",
  "bbox": [420, 158, 464, 294],
  "pipeline": {
    "depth_model": "depth-anything/DA3METRIC-LARGE",
    "detector_model": "IDEA-Research/grounding-dino-base + facebook/sam2.1-hiera-small",
    "latency_ms": 1075,
    "fov_deg": 72.0,
    "fov_source": "default"
  }
}
```
- **`answer` / `spoken_answer`** lead with what was asked. "How tall/wide/long/big" questions give that measurement first, then the distance. Other questions give the distance first.
- **`distance_meters`** is the straight-line distance from the camera, which is what a tape measure gives.
- **`measured`** says what was measured:
  - `detection`: the object named in the question
  - `roi`: the region the app sent
  - `center_object`: the object at the center of the view
  - `center`: the plain center box, used when nothing else applies, including when the named object wasn't found
- **`bbox`** is the measured region, `[x0, y0, x1, y1]` in the uploaded image's pixels. For an outlined object it's the tight box around the outline. The app can draw it.
- **`objects`** lists every measured object, in the order asked: `label`, `measured`, `distance_meters`, `distance_feet`, `estimated_dimensions_meters`, `elevation_meters` (only for "how high off the floor") and `bbox`. The top-level fields repeat the first one, so single-object clients can ignore the list.
- **`asked`** is what the question asked for, in order: `distance`, `height`, `width`, `length`, `size` or `elevation`. The answer leads with the first. It is never empty: a question that names nothing gives `["distance"]`.
- **`relation`** is `compare_distance`, `compare_size`, `gap` or `fit` when the question asked one about several objects; `gap_meters` is the closest distance between the first two for "how far apart".
- **`depth_scale`** is the factor applied to every measurement because a standard-size object was in view (see below), or `null`.
- **`pipeline.fov_deg` / `fov_source`** give the horizontal field of view used, and whether it came from the request (`request`) or is the calibrated default (`default`). `confidence_note` says the same in words.
`estimated_dimensions_meters` is `{"width", "height", "depth"}` when an ROI or a detection defines the object. With only the center box it is `null`, because the center box says nothing about object size.
- **`depth`** is front to back. It is measured from the visible part of the object, so it can come out short, and `confidence_note` says so. It is `null` when it couldn't be measured: the photo shows only the object's face, the object is thinner front to back than the depth map's noise, or there was no object mask.
- When depth is measured, a size answer writes it in `answer` ("The chair is roughly 1.5 by 3 by 1.5 feet (width by height by depth). It's about 6.5 feet away."). `spoken_answer` stays width by height, so Nova never says a depth that may be short.

Errors come back as `{"detail": "..."}`:
- 400: undecodable image or bad base64
- 401: missing or wrong API key (only when `NOVA_API_KEY` is set)
- 413: file too large
- 415: not JPEG or PNG
- 422: bad ROI or FOV
- 503: model unavailable

## How the estimate is computed
1. Focal length in pixels is `(W/2) / tan(hfov/2)`.
2. DA3METRIC returns a canonical depth. It is converted with `meters = focal_at_processed_res * output / 300` and then resized back to the full image.
3. The region is a center box (`NOVA_CENTER_FRACTION` of each axis), the ROI, or the chosen detection's box or mask. Its distance is the median of the valid depths between the 10th and 90th percentiles. A wide spread adds a "rough" caveat.
4. Size starts from the pinhole model: `width_m = box_width_px * distance / focal_px`. For an object with a mask, it is then corrected with an upright 3D box:
   - "Up" comes from the largest floor or table plane in the depth map, found with RANSAC; walls and ceilings are rejected. With no such plane, the camera is assumed level.
   - The mask is back-projected to 3D points. Height is their extent along "up". Width and depth are the sides of the smallest rectangle around their footprint on the ground, which follows the object's own sides.
   - This fixes the two main flat-box errors: an object seen from its corner looks as wide as its diagonal, and one seen from above shows its top as extra height.
   - Width stays within 0.6-3x the flat width. Height is taken from 3D only when a floor or table was found.

**Calibrating the field of view.** Distance scales directly with the assumed horizontal field of view; size doesn't depend on it. The default, `NOVA_DEFAULT_HFOV_DEG=72`, was calibrated from Ray-Ban Meta (Gen 2) portrait photos (3024×4032) of objects 5–7 ft away, measured with a tape measure. At that value each photo came within about ±10%. The photo metadata says a 13 mm-equivalent lens (about 90°), but the photos are lens-corrected, and the calibrated value also absorbs the depth model's own bias, so use the calibrated value. The calibrated angle spans the photo's short side, so a landscape photo from the same camera automatically gets the matching wider horizontal FOV.

To recalibrate, for example for another camera or with more photos:
1. Put photos in `backend/calibration/` named `<object>_<distance>.jpg`. A bare number means inches; `ft`, `m` and `cm` suffixes also work, e.g. `white_pillow_70.jpeg` or `door_6ft.jpg`. Use full, uncropped photos. The folder is git-ignored.
2. Run `python calibrate.py`. It measures each named object with the deployed server and prints the best-fitting field of view and the error per photo.

If a video stream or a crop has a different field of view, have the app send `fov_deg`.

## Layout
```
app/
  main.py            app factory; models load once at startup
  config.py          NOVA_* settings
  schemas.py         response/request models (the iOS contract)
  errors.py          domain errors -> HTTP status
  api/               routes (health, analyze) + dependencies
  models/            base.py protocols, depth_da3.py, depth_mock.py, registry.py
  services/          imaging, geometry, pipeline, phrasing
```

## Object detection

The Modal deployment turns on two extra models (`NOVA_DETECTORS=grounding_dino`, `NOVA_SEGMENTER=sam2`):

- **Grounding DINO** (`IDEA-Research/grounding-dino-base`) finds objects from a text description.
- **SAM 2** (`facebook/sam2.1-hiera-small`) outlines the found object, so distance and size come from the object's own pixels, not the background behind it.

**Understanding the question.** On Modal, a small open LLM, **Qwen2.5-1.5B-Instruct**, runs on the same GPU (`NOVA_QUERY_PARSER=llm`). It needs no account or API key and costs nothing per question. It returns JSON with:
- **objects**: every thing asked about, each with an optional side, up to 3 other names ("couch" → "sofa") and "all" ("both chairs", "the two cats").
- **measure**: what's wanted, in order: `distance`, `height`, `width`, `length`, `size` or `elevation` (how high off the floor). This replaces the word rules, so "how far is it, short answer" is no longer read as a height question.
- **relation**: `compare_distance` ("is the car closer than the tree"), `compare_size` ("which dog is bigger"), `gap` ("how far apart") or `fit` ("will this box fit through the door").
- **units**: metric or imperial, when said.

The LLM never writes the answer: the sentences and numbers come from the measurements. Two guards catch its mistakes: a relation is kept only if the question has comparison words, and an object that only appears as a place ("the stop sign across *the street*") is dropped. If its reply fails or is unusable, the word rules are used instead; they also find several objects ("the chair and the table") and relations. Locally the default is `rules`, which loads no model. Depth now runs alongside parsing and detection, which hides most of the LLM's time.

What gets measured, in order:
1. **An ROI from the app**, tightened to the object inside it by SAM 2.
2. **An object named in the question** ("how far is the red chair?" → `red chair`), or the `target` field. "On the left/right/top/bottom" picks among several matches; otherwise the match nearest the center wins.
3. **No object named** ("how big is that?"): SAM 2 outlines whatever is at the center of the view.
4. **The plain center box**, if none of the above applies.

If the named object isn't found, each of its other names is tried; if none is found, the answer says so ("I couldn't find a giraffe.") and gives the distance to the center instead. With several objects, the ones found are answered and the rest named as missing. Up to `NOVA_MAX_OBJECTS` (default 4) objects are measured per question; several of the same kind are called "the cat on the left/right" and so on.

**Standard sizes.** A single photo's metric depth is often off by one factor for the whole photo. When a door (2.03 m tall), stop sign (0.76 m wide), soda can or a few other fixed-size things are measured, every distance and size is scaled so that object comes out its standard size (only when the factor is 0.7–1.4, so a cabinet door called "door" is ignored). `depth_scale` and `confidence_note` report it. Turn off with `NOVA_REFERENCE_SCALING=false`.

**Size sanity check.** A size far outside what the object can be (a 2 m mug) adds "That seems too big for a mug, so the depth estimate may be off." The ranges come from a table of common objects. For anything else the LLM is asked for one, and since a 1.5B model's ranges are often wrong, those only go in `confidence_note`. Turn off with `NOVA_PLAUSIBILITY_CHECK=false`.

To stop look-alikes answering to the name (a cat matched as "giraffe"), the detector is also asked about 30 common objects alongside the requested one, and only matches labelled as the requested object are kept. Similar objects can still match: "red chair" matches a red couch.

If the full phrase finds nothing, the detector retries with its last word ("Ai4 sign" → "sign"), then retries both at a lower threshold. All of these run in one GPU batch. Walls, floors and buildings are in the comparison list but can't veto a match, so large objects on a wall (signs, posters, TVs) aren't thrown out. A "kind of" check keeps a slipper from losing to "shoe": a built-in table first, then the local LLM.

Detection adds about 0.3 s per question on the GPU, and cold starts take about 25 s. Tune with `NOVA_DETECTOR_MIN_SCORE` (default 0.3). `modal run modal_app.py::selftest` prints the detector's scores for objects that are and aren't in a sample photo.

## Adding a detector or segmenter
1. Implement the `Detector` protocol from `app/models/base.py`:
   ```python
   class GroundingDinoDetector:
       name = "grounding_dino"
       model_id = "IDEA-Research/grounding-dino-base"
       def detect(self, image, query) -> list[Detection]:  # query = object phrase, e.g. "red chair"
           ...  # return Detection(label, score, (x0, y0, x1, y1), mask_or_None)
   ```
2. Register it in `app/models/registry.py`:
   ```python
   @register_detector("grounding_dino")
   def _gdino(settings):
       from app.models.detector_gdino import GroundingDinoDetector
       return GroundingDinoDetector()
   ```
3. Set `NOVA_DETECTORS=grounding_dino`.

Segmenters follow the same pattern: implement `Segmenter` (`segment(image, box=..., point=...)` → mask), register with `@register_segmenter`, and set `NOVA_SEGMENTER`. A swap of the depth model works the same way through `register_depth`.
