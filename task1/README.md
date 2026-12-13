# Task 1: Conveyor Vision Monitor

## Run

From this directory, create and activate a virtual environment, then start the combined dashboard and ML service:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r backend\requirements.txt
uvicorn backend.app:app --host 127.0.0.1 --port 8001
```

Open `http://127.0.0.1:8001`. The simulation works without a camera. **AI camera** requests webcam access and streams frames to the Python service; camera permissions require localhost or HTTPS.

## Pipeline

The simulation gives repeatable conveyor, lighting, spacing, and pause conditions. The optional real-camera path uses YOLO for detections, ByteTrack for persistent IDs and line-crossing counts, calibrated track displacement for parcel speed, and OpenCV optical flow over a belt-only region for belt speed.

The initial `yolo11n.pt` weights are general-purpose rather than parcel-trained. For dependable recognition, label a YOLO-format dataset with separate boxes for parcels, including touching parcels and varied lighting. Start from [dataset.yaml.example](backend/dataset.yaml.example) and fine-tune:

```powershell
python backend\train.py --data C:\path\to\dataset.yaml --epochs 80
$env:MODEL_PATH = "runs/linewatch/parcel-detector/weights/best.pt"
$env:TARGET_CLASSES = "parcel"
uvicorn backend.app:app --host 127.0.0.1 --port 8001
```

Tune `PIXELS_PER_METER`, `COUNT_LINE_RATIO`, and `BELT_ROI` for the installed camera. Defaults are illustrative and need calibration.

## Tests

Run the Task 1 backend tests from this directory:

```powershell
python -m unittest backend.test_app
```

## In my words

I built a conveyor simulation and an ML camera path. YOLO finds objects, ByteTrack follows them, and optical flow measures belt motion separately. The starter weights are general-purpose; dependable parcel counts require labeled footage from the actual line.

## Artifacts

- [Simulation video](artifacts/linewatch-demo.webm)
- [ML integration smoke-test video](artifacts/linewatch-ml-demo.webm). It uses a browser-generated camera pattern and does not demonstrate parcel recognition; neither video has narration.
- [Desktop screenshot](artifacts/linewatch-demo.png)
- [Mobile screenshot](artifacts/linewatch-mobile.png)
- [ML camera screenshot](artifacts/linewatch-ai-camera.png)