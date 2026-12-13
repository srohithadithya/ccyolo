import asyncio
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response

from .classical_cv import create_synthetic_fruit_scene, detect_classical_instances


ROOT = Path(__file__).resolve().parent.parent
app = FastAPI(title="Task 2 Classical Photo Finder")


@app.get("/")
async def photo_lab() -> FileResponse:
    return FileResponse(ROOT / "index.html")


@app.get("/api/task2/sample")
async def sample_image() -> Response:
    image = create_synthetic_fruit_scene()
    encoded, buffer = cv2.imencode(".png", image)
    if not encoded:
        raise HTTPException(status_code=500, detail="Could not generate the sample image.")
    return Response(content=buffer.tobytes(), media_type="image/png")


@app.post("/api/task2/detect")
async def detect_image(request: Request) -> dict[str, Any]:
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


__all__ = ["app"]