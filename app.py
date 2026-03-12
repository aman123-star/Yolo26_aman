"""
FastAPI application for Lenskart warranty validation.
Eyewear detection using YOLO26-Nano (Classification) with TensorRT inference.
Target: sub-50ms latency on NVIDIA T4.
"""

import os
import time
from contextlib import asynccontextmanager

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile

# Lazy model load on first request
_model = None
MODEL_PATH = os.getenv("MODEL_PATH", "yolo26n-cls.engine")
EYEWEAR_CLASS_INDEX = int(os.getenv("EYEWEAR_CLASS_INDEX", "1"))
CONFIDENCE_THRESHOLD = 0.90


def get_model():
    """Load model once (TensorRT .engine preferred, fallback to .pt)."""
    global _model
    if _model is not None:
        return _model
    from ultralytics import YOLO

    path_engine = MODEL_PATH
    path_pt = path_engine.replace(".engine", ".pt") if path_engine.endswith(".engine") else path_engine
    if path_engine.endswith(".engine") and os.path.isfile(path_engine):
        _model = YOLO(path_engine, task="classify")
    elif os.path.isfile(path_pt):
        _model = YOLO(path_pt, task="classify")
    else:
        # Default: use pretrained name so app can run without export
        _model = YOLO("yolo26n-cls.pt", task="classify")
    return _model


def decode_image(file_bytes: bytes) -> np.ndarray:
    """Decode upload to numpy BGR (minimal CPU overhead with cv2)."""
    buf = np.frombuffer(file_bytes, dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Invalid image: could not decode")
    return img


def predict_eyewear(image: np.ndarray) -> tuple[bool, float, float]:
    """
    Run classification inference. Returns (is_eyewear, confidence, inference_time_ms).
    """
    model = get_model()
    t0 = time.perf_counter()
    results = list(model.predict(image, device="cuda", stream=True, verbose=False))
    inference_time_ms = (time.perf_counter() - t0) * 1000.0

    if not results:
        return False, 0.0, inference_time_ms

    result = results[0]
    probs = result.probs
    if probs is None:
        return False, 0.0, inference_time_ms

    probs_data = probs.data
    num_classes = len(probs_data)
    # Eyewear class probability (for binary: index 1 = eyewear)
    eyewear_idx = min(EYEWEAR_CLASS_INDEX, num_classes - 1) if num_classes else 0
    confidence = float(probs_data[eyewear_idx])
    is_eyewear = confidence > 0.5
    return is_eyewear, confidence, inference_time_ms


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Preload model at startup so first request is fast."""
    get_model()
    yield
    # Optional: clear model on shutdown
    global _model
    _model = None


app = FastAPI(
    title="Eyewear Detection API",
    description="Lenskart warranty validation — identify if image contains eyewear",
    lifespan=lifespan,
)


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """
    POST /predict: upload an image; returns is_eyewear, confidence, status, inference_time_ms.
    status is "approved" if confidence > 0.90, else "review".
    """
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(400, "Expected an image file")

    try:
        raw = await file.read()
    except Exception as e:
        raise HTTPException(400, f"Failed to read file: {e}") from e

    try:
        image = decode_image(raw)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e

    try:
        is_eyewear, confidence, inference_time_ms = predict_eyewear(image)
    except Exception as e:
        raise HTTPException(500, f"Inference failed: {e}") from e

    status = "approved" if confidence > CONFIDENCE_THRESHOLD else "review"

    return {
        "is_eyewear": is_eyewear,
        "confidence": round(confidence, 4),
        "status": status,
        "inference_time_ms": round(inference_time_ms, 2),
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8000,
        workers=1,
    )
