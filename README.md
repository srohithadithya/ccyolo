# Linewatch Conveyor Monitor

## Run The Simulation

Open `index.html` in a browser, or serve this folder locally:

```powershell
python -m http.server 8000
```

Then visit `http://localhost:8000`. Use the belt setpoint, pause, changing-light, auto-feed, and add-parcel controls to exercise the live monitor. **Record clip** saves a WebM recording from the camera view.

## Run The ML Camera

The dashboard can use a webcam with the Python inference service. Camera access is requested only after pressing **AI camera**. Localhost is a secure browser context; remote deployments need HTTPS.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r backend\requirements.txt
uvicorn backend.app:app --host 127.0.0.1 --port 8001
```

Open `http://127.0.0.1:8001` and press **AI camera**. The first run downloads Ultralytics' small pretrained YOLO model. It can exercise the detector/tracker path, but it is a general object model, not parcel-trained; recognition of the plant's packages requires labeled conveyor images and fine-tuning.

Create a YOLO-format dataset with separate bounding boxes for each parcel, including touching parcels and varied lighting. Start from [dataset.yaml.example](backend/dataset.yaml.example), then train:

```powershell
python backend\train.py --data C:\path\to\dataset.yaml --epochs 80
$env:MODEL_PATH = "runs/linewatch/parcel-detector/weights/best.pt"
$env:TARGET_CLASSES = "parcel"
uvicorn backend.app:app --host 127.0.0.1 --port 8001
```

Tune `PIXELS_PER_METER`, `COUNT_LINE_RATIO`, and `BELT_ROI` for the installed camera. The backend uses YOLO for detections, ByteTrack for persistent IDs and line-crossing counts, and OpenCV optical flow over a belt-only region for belt speed. The scale and ROI defaults are illustrative and must be calibrated for the camera view.

## Plan of action

1. Render a conveyor camera view with parcels, moving belt texture, and controllable pauses and illumination changes.
2. Detect parcels with YOLO, associate them across frames with ByteTrack, estimate parcel speed from calibrated track movement, and count each track once at a virtual line.
3. Estimate belt speed independently with OpenCV optical flow over a calibrated belt-only region; test the camera stream, line crossings, belt stops, and illumination changes.

## In my words

I built a conveyor simulation and an ML camera path. The ML path uses YOLO to find objects, ByteTrack to keep their IDs, and optical flow to measure belt motion separately. The starter weights are general-purpose; for dependable parcel counts, I need to fine-tune them on labeled footage from the actual line.

The original browser simulation remains available as a repeatable fallback. The ML camera mode processes a real webcam feed, but production accuracy depends on a parcel-specific model, camera calibration, a belt ROI with visible texture, and validation against the plant's actual footage.

## Task 2: Unseen Items, No Detector

Open `http://127.0.0.1:8001/task2`. Upload a photo or use **Use camera** and **Take photo**. **Try sample** loads a clearly synthetic test scene containing four apples and four oranges; the app should label all eight instances.

Task 2 uses only OpenCV classical vision: hand-set HSV color masks propose red/green apple-like and orange-colored regions, morphology cleans the masks, distance-transform peaks seed watershed to split touching objects, and contour size, aspect ratio, circularity, and solidity filter candidates. It loads no YOLO or other pretrained detector. The `score` is a shape/color match score, not a probability. It works best with distinct fruit colors, even lighting, visible object boundaries, and a plain background; the synthetic scene is a repeatable check, not a substitute for a real captured photo.

The single-photo endpoint accepts JPEG/PNG bytes at `/api/task2/detect`; the sample image is available at `/api/task2/sample`. It downsizes large images for processing and limits uploads to 12 MB and 24 megapixels.

## Shareable Artifacts

- `artifacts/linewatch-demo.webm` shows the conveyor simulation and its live metrics.
- `artifacts/linewatch-ml-demo.webm` is a webcam-to-model smoke test using a browser-generated camera pattern; it does not demonstrate parcel recognition. Neither clip has narration.
- `artifacts/linewatch-demo.png` and `artifacts/linewatch-mobile.png` show the simulation layout at desktop and mobile sizes.
- Task 2's synthetic fruit scene and labeled result are available at `artifacts/task2-fruit-sample.png` and `artifacts/task2-fruit-annotated.png`.

Share the source, this README, and the simulation clip for the demonstration. The ML clip is useful as an integration check only. Do not include `.venv` or downloaded `.pt` weights; recreate the environment from `backend/requirements.txt` and let Ultralytics download the starter model, or supply your own trained weights.