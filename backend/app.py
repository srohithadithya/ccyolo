import asyncio
import os
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response
from starlette.websockets import WebSocketState

from backend.classical_cv import create_synthetic_fruit_scene, detect_classical_instances

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None


ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = os.getenv("MODEL_PATH", "yolo11n.pt")
PIXELS_PER_METER = float(os.getenv("PIXELS_PER_METER", "200"))
COUNT_LINE_RATIO = float(os.getenv("COUNT_LINE_RATIO", "0.77"))
TARGET_CLASSES = {
    name.strip().lower()
    for name in os.getenv("TARGET_CLASSES", "").split(",")
    if name.strip()
}
BELT_ROI = tuple(
    float(value)
    for value in os.getenv("BELT_ROI", "0.05,0.70,0.95,0.94").split(",")
)

app = FastAPI(title="Linewatch ML Conveyor Monitor")

_model: Any = None
_model_lock = threading.Lock()
_camera_lock = asyncio.Lock()


@app.get("/")
async def dashboard() -> FileResponse:
    return FileResponse(ROOT / "index.html")


@app.get("/task2")
async def task2_page() -> FileResponse:
    return FileResponse(ROOT / "task2.html")


@app.get("/api/task2/sample")
async def task2_sample() -> Response:
    image = create_synthetic_fruit_scene()
    encoded, buffer = cv2.imencode(".png", image)
    if not encoded:
        raise HTTPException(status_code=500, detail="Could not generate the sample image.")
    return Response(content=buffer.tobytes(), media_type="image/png")


@app.post("/api/task2/detect")
async def task2_detect(request: Request) -> dict[str, Any]:
    image_bytes = await request.body()
    if not image_bytes or len(image_bytes) > 12 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Upload an image smaller than 12 MB.")
    encoded = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=400, detail="The uploaded file is not a readable image.")
    if image.shape[0] * image.shape[1] > 24_000_000:
        raise HTTPException(status_code=413, detail="Image dimensions exceed the 24 MP limit.")
    detections = await asyncio.to_thread(detect_classical_instances, image)
    return {
        "method": "HSV color masks + distance-transform watershed + contour filters",
        "width": image.shape[1],
        "height": image.shape[0],
        "count": len(detections),
        "apples": sum(item["label"] == "Apple" for item in detections),
        "oranges": sum(item["label"] == "Orange" for item in detections),
        "detections": detections,
    }


def get_model() -> Any:
    global _model
    if _model is None:
        if YOLO is None:
            raise RuntimeError(
                "Ultralytics is missing. Install backend/requirements.txt first."
            )
        with _model_lock:
            if _model is None:
                _model = YOLO(MODEL_PATH)
    return _model


def _estimate_belt_speed(
    previous_gray: np.ndarray | None,
    current_gray: np.ndarray,
    elapsed: float,
) -> tuple[float, np.ndarray]:
    if previous_gray is None or elapsed <= 0:
        return 0.0, current_gray

    height, width = current_gray.shape
    x1, y1, x2, y2 = BELT_ROI
    left = max(0, min(width - 1, int(x1 * width)))
    top = max(0, min(height - 1, int(y1 * height)))
    right = max(left + 1, min(width, int(x2 * width)))
    bottom = max(top + 1, min(height, int(y2 * height)))
    previous_roi = previous_gray[top:bottom, left:right]
    current_roi = current_gray[top:bottom, left:right]
    flow = cv2.calcOpticalFlowFarneback(
        previous_roi, current_roi, None, 0.5, 3, 15, 3, 5, 1.2, 0
    )
    horizontal_flow = flow[:, :, 0]
    valid = (np.abs(horizontal_flow) >= 0.15) & (np.abs(horizontal_flow) <= 35)
    if not np.any(valid):
        return 0.0, current_gray
    pixels_per_frame = float(np.median(np.abs(horizontal_flow[valid])))
    return pixels_per_frame / elapsed / PIXELS_PER_METER, current_gray


def _analyze_frame(
    image_bytes: bytes,
    model: Any,
    tracks: dict[int, dict[str, float]],
    counted_ids: set[int],
    total_count: int,
    previous_gray: np.ndarray | None,
    previous_time: float | None,
    belt_speed: float,
    latest_object_speed: float,
) -> tuple[dict[str, Any], np.ndarray | None, float, float, int, float]:
    encoded = np.frombuffer(image_bytes, dtype=np.uint8)
    frame = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("Frame could not be decoded as an image.")

    now = time.perf_counter()
    elapsed = now - previous_time if previous_time is not None else 0.0
    result = model.track(
        frame,
        persist=True,
        tracker="bytetrack.yaml",
        conf=0.25,
        imgsz=640,
        verbose=False,
    )[0]
    current_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    belt_instant, current_gray = _estimate_belt_speed(
        previous_gray, current_gray, elapsed
    )
    belt_speed = belt_speed * 0.7 + belt_instant * 0.3 if elapsed else 0.0

    height, width = frame.shape[:2]
    count_line = int(width * COUNT_LINE_RATIO)
    names = result.names
    detections: list[dict[str, Any]] = []
    boxes = result.boxes
    if boxes is not None and len(boxes):
        coords = boxes.xyxy.cpu().numpy()
        class_ids = boxes.cls.int().cpu().tolist()
        confidences = boxes.conf.cpu().tolist()
        track_ids = boxes.id.int().cpu().tolist() if boxes.id is not None else [None] * len(boxes)

        for box, class_id, confidence, track_id in zip(
            coords, class_ids, confidences, track_ids
        ):
            class_name = str(names[class_id])
            if TARGET_CLASSES and class_name.lower() not in TARGET_CLASSES:
                continue
            x1, y1, x2, y2 = (float(value) for value in box)
            center_x = (x1 + x2) / 2
            speed = 0.0
            if track_id is not None:
                previous = tracks.get(track_id)
                if previous is not None and elapsed > 0:
                    instant_speed = (center_x - previous["x"]) / elapsed / PIXELS_PER_METER
                    speed = previous["speed"] * 0.55 + instant_speed * 0.45
                    if previous["x"] < count_line <= center_x and track_id not in counted_ids:
                        total_count += 1
                        counted_ids.add(track_id)
                        latest_object_speed = abs(speed)
                elif previous is not None:
                    speed = previous["speed"]
                tracks[track_id] = {"x": center_x, "speed": speed, "last_seen": now}

            detections.append(
                {
                    "id": track_id,
                    "label": class_name,
                    "confidence": round(float(confidence), 3),
                    "x1": round(x1, 1),
                    "y1": round(y1, 1),
                    "x2": round(x2, 1),
                    "y2": round(y2, 1),
                    "speedMps": round(abs(speed), 3),
                }
            )

    for track_id, track in list(tracks.items()):
        if now - track["last_seen"] > 2.0:
            tracks.pop(track_id)
            counted_ids.discard(track_id)

    active_speeds = [item["speedMps"] for item in detections if item["id"] is not None]
    object_speed = active_speeds[-1] if active_speeds else latest_object_speed
    return (
        {
            "type": "metrics",
            "count": total_count,
            "objectSpeedMps": round(object_speed, 3),
            "beltSpeedMps": round(max(0.0, belt_speed), 3),
            "countLine": count_line,
            "width": width,
            "height": height,
            "detections": detections,
            "fps": round(1 / elapsed, 1) if elapsed > 0 else 0,
            "model": Path(MODEL_PATH).name,
        },
        current_gray,
        now,
        belt_speed,
        total_count,
        latest_object_speed,
    )


@app.get("/api/status")
async def status() -> dict[str, Any]:
    return {
        "ok": True,
        "model": Path(MODEL_PATH).name,
        "modelLoaded": _model is not None,
        "targetClasses": sorted(TARGET_CLASSES),
        "pixelsPerMeter": PIXELS_PER_METER,
        "countLineRatio": COUNT_LINE_RATIO,
        "beltRoi": BELT_ROI,
    }


@app.websocket("/ws/infer")
async def infer(websocket: WebSocket) -> None:
    await websocket.accept()
    if _camera_lock.locked():
        await websocket.send_json({"type": "error", "message": "The camera is already in use."})
        await websocket.close(code=1013)
        return

    await _camera_lock.acquire()
    tracks: dict[int, dict[str, float]] = {}
    counted_ids: set[int] = set()
    total_count = 0
    previous_gray = None
    previous_time = None
    belt_speed = 0.0
    latest_object_speed = 0.0
    try:
        model = await asyncio.to_thread(get_model)
        await websocket.send_json({"type": "ready", "model": Path(MODEL_PATH).name})
        while websocket.client_state == WebSocketState.CONNECTED:
            image_bytes = await websocket.receive_bytes()
            try:
                (
                    payload,
                    previous_gray,
                    previous_time,
                    belt_speed,
                    total_count,
                    latest_object_speed,
                ) = (
                    await asyncio.to_thread(
                        _analyze_frame,
                        image_bytes,
                        model,
                        tracks,
                        counted_ids,
                        total_count,
                        previous_gray,
                        previous_time,
                        belt_speed,
                        latest_object_speed,
                    )
                )
                await websocket.send_json(payload)
            except ValueError as error:
                await websocket.send_json({"type": "error", "message": str(error)})
    except WebSocketDisconnect:
        pass
    except Exception as error:
        if websocket.client_state == WebSocketState.CONNECTED:
            await websocket.send_json({"type": "error", "message": str(error)})
    finally:
        _camera_lock.release()


__all__ = ["app"]
